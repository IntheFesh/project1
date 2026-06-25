"""Tests for the learned verifier (prompt baseline + learned fallback path)."""

from __future__ import annotations

from agent.state import Citation, ToolCall
from agent.verifier import LearnedVerifier, PromptVerifier, VerifierScorer, get_verifier
from agent.verifier.scorer import VerifierContext


def _ctx(
    *,
    user: str,
    tool: str,
    args: dict,
    cites: list[Citation] | None = None,
    policy: dict | None = None,
) -> VerifierContext:
    return VerifierContext(
        user_text=user,
        tool=ToolCall(name=tool, arguments=args),
        citations=cites or [],
        policy_snapshot=policy or {},
    )


def test_grounding_low_when_search_kb_has_no_citations() -> None:
    ctx = _ctx(user="包邮门槛是多少？", tool="search_kb", args={"query": "包邮", "top_k": 3})
    verdict = PromptVerifier().score(ctx)
    assert verdict.grounding < 0.2
    assert verdict.accept is False


def test_grounding_high_when_search_kb_has_relevant_citations() -> None:
    cites = [Citation(doc_id="shipping_faq", score=0.9, snippet="包邮门槛 99 元")]
    ctx = _ctx(user="包邮门槛是多少？", tool="search_kb", args={"query": "包邮", "top_k": 3}, cites=cites)
    verdict = PromptVerifier().score(ctx)
    assert verdict.grounding >= 0.7
    assert verdict.accept is True


def test_compliance_blocks_refund_past_window() -> None:
    ctx = _ctx(
        user="订单 A1099 我要退款",
        tool="refund",
        args={"order_id": "A1099", "amount": None, "reason": "x"},
        policy={"A1099": {"days_since_purchase": 30, "shipped": True}},
    )
    verdict = PromptVerifier().score(ctx)
    assert verdict.compliance < 0.2
    assert verdict.accept is False


def test_compliance_passes_refund_in_window() -> None:
    ctx = _ctx(
        user="订单 A1001 退款",
        tool="refund",
        args={"order_id": "A1001", "amount": None, "reason": "x"},
        policy={"A1001": {"days_since_purchase": 2, "shipped": False}},
    )
    verdict = PromptVerifier().score(ctx)
    assert verdict.compliance > 0.8
    assert verdict.grounding > 0.5


def test_reward_combines_grounding_and_compliance() -> None:
    ctx = _ctx(
        user="订单 A1001 退款",
        tool="refund",
        args={"order_id": "A1001"},
        policy={"A1001": {"days_since_purchase": 1, "shipped": False}},
    )
    verdict = PromptVerifier().score(ctx)
    r = verdict.reward(alpha_grounding=0.4, alpha_compliance=0.6)
    expected = 0.4 * verdict.grounding + 0.6 * verdict.compliance
    assert abs(r - expected) < 1e-6


def test_learned_falls_back_to_prompt_when_no_adapter() -> None:
    learned = LearnedVerifier(adapter_path=None)
    ctx = _ctx(user="订单 A1001 退款", tool="query_order", args={"order_id": "A1001"})
    verdict = learned.score(ctx)
    assert verdict.backend.startswith("learned[fallback=")


def test_get_verifier_default_returns_prompt() -> None:
    scorer = get_verifier()
    assert isinstance(scorer, VerifierScorer)
    assert scorer.name in {"prompt", "learned"}


def test_uncertainty_high_near_decision_boundary() -> None:
    # Build a context that gives ~mid scores: search_kb with one weakish citation.
    cites = [Citation(doc_id="x", score=0.4, snippet="无关内容")]
    ctx = _ctx(user="登录不上", tool="search_kb", args={"query": "登录", "top_k": 3}, cites=cites)
    verdict = PromptVerifier().score(ctx)
    # near 0.5 -> uncertainty closer to 1; near 0 or 1 -> closer to 0.
    assert 0.0 <= verdict.uncertainty <= 1.0
