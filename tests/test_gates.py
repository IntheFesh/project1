"""Tests for the Gate 1 / Gate 2 evaluation harness and ablation runner."""

from __future__ import annotations

from pathlib import Path

from agent.tools.services import ServiceDesk
from eval.ablations import run_ablations
from eval.gate1_verifier import _ctx_from_example, run_gate1
from eval.gate2_reward import run_gate2
from finetune.build_verifier_data import build_samples, write_jsonl
from finetune.train_verifier import VerifierExample, load_examples, stratified_split
from rag.pipeline import build_default_kb_search
from serving.client import ScriptedLLMClient


def test_build_verifier_data_emits_balanced_pairs(tmp_path: Path) -> None:
    samples = build_samples()
    out = tmp_path / "verifier.jsonl"
    n = write_jsonl(samples, out)
    assert n > 0
    # Each axis should have both 0 and 1 represented.
    g = {s.labels["grounding"] for s in samples}
    c = {s.labels["compliance"] for s in samples}
    assert g == {0, 1}
    assert c == {0, 1}


def test_load_and_stratified_split(tmp_path: Path) -> None:
    samples = build_samples()
    out = tmp_path / "verifier.jsonl"
    write_jsonl(samples, out)
    examples = load_examples(out)
    assert examples and isinstance(examples[0], VerifierExample)
    train, val = stratified_split(examples)
    assert len(train) + len(val) == len(examples)
    assert len(val) >= 1


def test_ctx_from_example_roundtrip(tmp_path: Path) -> None:
    samples = build_samples()
    ex = VerifierExample.model_validate(samples[0].model_dump())
    ctx = _ctx_from_example(ex)
    assert ctx.user_text
    assert ctx.tool.name


def test_gate1_runs_end_to_end_off_gpu(tmp_path: Path) -> None:
    data = tmp_path / "verifier.jsonl"
    write_jsonl(build_samples(), data)
    report = run_gate1(str(data))
    # Off-GPU, learned falls back to prompt, so the deltas are ~0 and the gate
    # must NOT pass. That is the intended Phase-1 behavior: the gate proves the
    # baseline is the baseline.
    assert report.grounding.n > 0
    assert report.overall_pass is False


def test_gate2_runs_three_configs() -> None:
    services = ServiceDesk(kb_search=build_default_kb_search())
    tasks = [
        {"prompt": "订单 A1001 查一下", "expected_tool": "query_order"},
        {"prompt": "A1009 我要退款", "expected_tool": "refund"},
    ]
    report = run_gate2(tasks, client=ScriptedLLMClient())
    assert report.baseline.n == 2
    assert report.gate_only.n == 2
    assert report.gate_and_reward.n == 2
    # All three keys present on deltas.
    assert {"mean", "ci_low", "ci_high", "p_value"} <= set(report.delta_reward_minus_gate)
    assert {"mean", "ci_low", "ci_high", "p_value"} <= set(report.delta_gate_minus_baseline)
    # services is only used to make sure the helper is imported (avoid unused).
    assert services is not None


def test_ablations_emit_a_report_with_cells(tmp_path: Path) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text(
        "\n".join(
            [
                '{"outcome": 1.0, "verifier_accepted": true, "outcome_no_reward": 0.5, "outcome_text_only": 1.0}',
                '{"outcome": 0.0, "verifier_accepted": false, "outcome_no_reward": 0.0, "outcome_text_only": 1.0}',
                '{"outcome": 1.0, "verifier_accepted": true, "outcome_no_reward": 0.5, "outcome_text_only": 0.0}',
            ]
        )
    )
    report = run_ablations(str(rollouts))
    names = {cell.name for cell in report.cells}
    assert {"core", "gate_only", "reward_only", "no_router", "orchestration_only"} <= names
    assert "no_router" in report.deltas
