"""LangGraph wiring: planner → route_modality → tool_select → tool_executor →
policy_check → verify → responder.

GroundArena adds two nodes to the original PolicyArena loop:

* ``route_modality`` — verifier-driven router decision; sets ``state.modality``.
  Currently informational (the tool_select uses the same client for both
  paths), but tied into the verifier so the choice is auditable.
* ``verify`` — learned grounding+compliance gate. Sits *after* the deterministic
  policy check so the rule gate keeps its hard-rule guarantee and the verifier
  catches softer failures (grounding, off-topic borderline calls).

The verifier can be turned off (``gate_verifier=False``) for the
"verifier-as-reward-only" ablation; the trace is still emitted so train-time
reward shaping picks it up.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.nodes.planner import planner
from agent.nodes.policy_check import policy_check
from agent.nodes.responder import responder
from agent.nodes.tool_executor import tool_executor
from agent.nodes.tool_select import tool_select
from agent.nodes.verify import verify
from agent.router import route as router_route
from agent.state import AgentState
from agent.tools.services import ServiceDesk
from agent.verifier import VerifierScorer, get_verifier
from serving.client import LLMClient

NODE_ORDER: tuple[str, ...] = (
    "planner",
    "route_modality",
    "tool_select",
    "tool_executor",
    "policy_check",
    "verify",
    "responder",
)


def _route_after_select(state: AgentState) -> str:
    """Skip execution/policy when the model answered directly (no tool)."""
    return "tool_executor" if state.selected_tool is not None else "responder"


def _route_after_verify(state: AgentState, max_steps: int) -> str:
    """Loop back for another tool while within budget; stop on a violation or the cap."""
    if state.violations:
        return "responder"  # any violation — deterministic or verifier — ends the turn
    if state.steps >= max_steps:
        return "responder"
    return "tool_select"


def route_modality(state: AgentState) -> dict[str, Any]:
    """Set ``state.modality`` from the verifier-driven router.

    On the first pass there is no verifier verdict yet, so the router falls back
    to the cheap visual-cue heuristic. On subsequent passes the latest verdict
    drives escalation.
    """
    latest = state.verifier_trace[-1] if state.verifier_trace else None
    # latest is a VerifierTrace, not a VerifierVerdict — they share the same scalar fields
    # the router actually reads, so we adapt with a duck-typed shim.
    decision = router_route(
        state.last_user_text(),
        latest,  # type: ignore[arg-type]  — only reads .grounding/.uncertainty
        visual_evidence=state.visual_evidence,
    )
    return {"modality": decision.modality.value}


def build_graph(
    client: LLMClient,
    services: ServiceDesk,
    checkpointer: Any | None = None,
    max_steps: int = 2,
    *,
    verifier: VerifierScorer | None = None,
    gate_verifier: bool = True,
) -> CompiledStateGraph:
    """Build and compile the agent graph with checkpointing.

    Args:
        verifier: the learned grounding+compliance scorer. Defaults to the
            env-selected backend (``VERIFIER_BACKEND``; ``prompt`` if unset).
        gate_verifier: when ``False`` the verify node still records its verdict
            but does not block — used for the "reward-only" ablation.
    """
    scorer = verifier or get_verifier()

    builder = StateGraph(AgentState)
    builder.add_node("planner", planner)
    builder.add_node("route_modality", route_modality)
    builder.add_node("tool_select", lambda s: tool_select(s, client))
    builder.add_node("tool_executor", lambda s: tool_executor(s, client, services))
    builder.add_node("policy_check", lambda s: policy_check(s, services))
    builder.add_node("verify", lambda s: verify(s, services, scorer, gate=gate_verifier))
    builder.add_node("responder", responder)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "route_modality")
    builder.add_edge("route_modality", "tool_select")
    builder.add_conditional_edges(
        "tool_select",
        _route_after_select,
        {"tool_executor": "tool_executor", "responder": "responder"},
    )
    builder.add_edge("tool_executor", "policy_check")
    builder.add_edge("policy_check", "verify")
    builder.add_conditional_edges(
        "verify",
        lambda s: _route_after_verify(s, max_steps),
        {"tool_select": "tool_select", "responder": "responder"},
    )
    builder.add_edge("responder", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


def run_turn(
    text: str,
    client: LLMClient,
    services: ServiceDesk,
    thread_id: str = "default",
    graph: CompiledStateGraph | None = None,
    max_steps: int = 2,
    tool_choice_override: str | None = None,
    *,
    visual_evidence: list[dict[str, Any]] | None = None,
    verifier: VerifierScorer | None = None,
    gate_verifier: bool = True,
) -> AgentState:
    """Run one user turn through the graph and return the final ``AgentState``."""
    graph = graph or build_graph(
        client, services, max_steps=max_steps,
        verifier=verifier, gate_verifier=gate_verifier,
    )
    initial: dict[str, Any] = {"messages": [{"role": "user", "content": text}]}
    if tool_choice_override is not None:
        initial["tool_choice_override"] = tool_choice_override
    if visual_evidence:
        initial["visual_evidence"] = visual_evidence
    result = graph.invoke(
        initial,
        config={"configurable": {"thread_id": thread_id}},
    )
    return result if isinstance(result, AgentState) else AgentState.model_validate(result)
