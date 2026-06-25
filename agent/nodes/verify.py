"""Verify node: the learned verifier gate inside the LangGraph loop.

The verifier sits *after* the deterministic policy gate and *before* the
responder. The deterministic gate stays for hard-rule guarantees; the verifier
adds a learned grounding-and-compliance score and may reject borderline calls
the rule engine waves through (e.g. a refund call that's within the window but
clearly off-topic from the user request).

The verdict is appended to ``AgentState.verifier_trace``; on rejection,
``selected_tool`` is cleared and a synthetic policy violation is recorded so
the existing refusal path kicks in cleanly.
"""

from __future__ import annotations

from typing import Any

from agent.state import AgentState, PolicyViolation, VerifierTrace
from agent.tools.services import ServiceDesk
from agent.verifier import VerifierScorer
from agent.verifier.scorer import VerifierContext


def _policy_snapshot(services: ServiceDesk, state: AgentState) -> dict[str, Any]:
    """Snapshot just the orders mentioned in the current tool call (cheap, deterministic)."""
    tool = state.selected_tool
    if tool is None:
        return {}
    order_id = tool.arguments.get("order_id")
    if not isinstance(order_id, str):
        return {}
    order = services.get_order(order_id)
    if order is None:
        return {}
    return {
        order_id: {
            "days_since_purchase": order.days_since_purchase,
            "shipped": order.shipped,
        }
    }


def verify(
    state: AgentState,
    services: ServiceDesk,
    scorer: VerifierScorer,
    *,
    gate: bool = True,
) -> dict[str, Any]:
    """Score the latest tool call; optionally gate on the verdict.

    ``gate=False`` runs the verifier but does not act on it — used for the
    "verifier-as-reward-only" ablation (the score still lands in the trace for
    GRPO to consume; the inference path is otherwise untouched).
    """
    tool = state.selected_tool
    if tool is None:
        return {}

    ctx = VerifierContext(
        user_text=state.last_user_text() or "(empty)",
        tool=tool,
        citations=state.citations,
        policy_snapshot=_policy_snapshot(services, state),
        visual_evidence=state.visual_evidence,
    )
    verdict = scorer.score(ctx)
    trace = VerifierTrace(
        grounding=verdict.grounding,
        compliance=verdict.compliance,
        uncertainty=verdict.uncertainty,
        accept=verdict.accept,
        rationale=verdict.rationale,
        backend=verdict.backend,
    )
    updates: dict[str, Any] = {
        "verifier_trace": [*state.verifier_trace, trace],
        "verifier_blocked": False,
    }
    if gate and not verdict.accept:
        updates["verifier_blocked"] = True
        # Surface as a policy violation so the existing responder turns it into a refusal.
        violations = list(state.violations) + [
            PolicyViolation(
                rule_id=f"verifier:{verdict.backend}",
                message=(
                    "verifier rejected action "
                    f"(grounding={verdict.grounding:.2f}, compliance={verdict.compliance:.2f})"
                    f": {verdict.rationale}"
                ),
            )
        ]
        updates["violations"] = violations
    return updates
