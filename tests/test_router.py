"""Tests for the verifier-driven modality router."""

from __future__ import annotations

from agent.router import Modality, route
from agent.verifier.scorer import VerifierVerdict


def _verdict(grounding: float, uncertainty: float = 0.1) -> VerifierVerdict:
    return VerifierVerdict(
        grounding=grounding,
        compliance=0.9,
        uncertainty=uncertainty,
        accept=grounding >= 0.5,
        rationale="",
        backend="prompt",
    )


def test_router_stays_text_without_visual_cue() -> None:
    decision = route("订单 A1001 状态", _verdict(0.2))
    assert decision.modality is Modality.TEXT


def test_router_escalates_on_explicit_screenshot_keyword() -> None:
    decision = route("看一下这张截图里订单的发货状态", _verdict(0.3, uncertainty=0.9))
    assert decision.modality is Modality.MULTIMODAL


def test_router_escalates_on_file_extension() -> None:
    decision = route("把 invoice.pdf 里的金额抓出来", _verdict(0.2))
    assert decision.modality is Modality.MULTIMODAL


def test_router_stays_text_when_verifier_confident() -> None:
    decision = route(
        "这张截图里的订单号是 A1001 吗", _verdict(0.95, uncertainty=0.05)
    )
    assert decision.modality is Modality.TEXT


def test_router_default_multimodal_when_verifier_missing() -> None:
    decision = route("看下这张截图", None, visual_evidence=[{"doc_id": "x"}])
    assert decision.modality is Modality.MULTIMODAL


def test_router_records_reasons() -> None:
    decision = route("查 A1001", _verdict(0.9))
    assert decision.reasons
    assert any("visual" in r for r in decision.reasons)
