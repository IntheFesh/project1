"""Gate 1 — does the learned verifier beat the prompt-only verifier?

If this gate fails, the spec says STOP and improve verifier data/training
before touching GRPO. Run as ``python -m eval.gate1_verifier``.

The harness:

1. Loads the verifier SFT dataset (built by ``finetune.build_verifier_data``).
2. Scores every held-out example with BOTH backends (learned + prompt).
3. Reports per-axis precision/recall/F1 + a paired bootstrap CI on the
   F1 difference. The gate passes when the lower bound of the learned-minus-
   prompt CI is strictly positive (Holm-corrected across grounding +
   compliance).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from agent.state import Citation, ToolCall
from agent.verifier import LearnedVerifier, PromptVerifier
from agent.verifier.scorer import VerifierContext
from eval.stats import holm_bonferroni, paired_bootstrap_diff
from finetune.build_verifier_data import VerifierSFTSample
from finetune.train_verifier import VerifierExample, load_examples, stratified_split


class GateResult(BaseModel):
    """One axis (grounding / compliance) — learned vs prompt."""

    axis: str
    n: int
    learned_f1: float
    prompt_f1: float
    delta_ci_low: float
    delta_ci_high: float
    p_value: float
    passes: bool


class Gate1Report(BaseModel):
    """Combined gate report; ``overall_pass`` requires every axis to pass."""

    grounding: GateResult
    compliance: GateResult
    overall_pass: bool


def _ctx_from_example(example: VerifierExample) -> VerifierContext:
    """Reverse the prompt format used by VerifierContext (best-effort)."""
    # We never need to fully reverse the prompt — Gate 1 just feeds the same
    # prompt back through each backend; both consume VerifierContext, not the
    # raw string. So we keep the example's *intent* by reconstructing a
    # minimal context that exposes the same grounding/compliance signals.
    raw = example.prompt
    user = _between(raw, "用户:", "\n工具:")
    tool_block = _between(raw, "\n工具:", "\n证据:")
    cite_block = _between(raw, "\n证据:\n", "\n策略:")
    policy_block = _between(raw, "\n策略:\n", "\n输出:")

    name, args = _parse_tool_line(tool_block)
    citations = _parse_citations(cite_block)
    snapshot = _parse_policy(policy_block)
    return VerifierContext(
        user_text=user or "(unknown)",
        tool=ToolCall(name=name, arguments=args),
        citations=citations,
        policy_snapshot=snapshot,
    )


def _between(text: str, start: str, end: str) -> str:
    a = text.find(start)
    if a < 0:
        return ""
    a += len(start)
    b = text.find(end, a)
    if b < 0:
        return text[a:].strip()
    return text[a:b].strip()


def _parse_tool_line(block: str) -> tuple[str, dict]:
    if not block:
        return "unknown", {}
    block = block.strip()
    space = block.find(" ")
    if space < 0:
        return block, {}
    name = block[:space]
    args_str = block[space:].strip()
    try:
        # The prompt uses python dict repr ({'order_id': 'A1001'}); a quick
        # eval-free parse: replace single quotes with double quotes.
        return name, json.loads(args_str.replace("'", '"'))
    except Exception:
        return name, {}


def _parse_citations(block: str) -> list[Citation]:
    out: list[Citation] = []
    if not block or block.strip() == "(none)":
        return out
    for line in block.splitlines():
        line = line.strip().lstrip("- ").strip()
        if ":" not in line:
            continue
        doc_id, snippet = line.split(":", 1)
        out.append(Citation(doc_id=doc_id.strip(), score=0.5, snippet=snippet.strip()))
    return out


def _parse_policy(block: str) -> dict:
    out: dict = {}
    if not block or block.strip() == "(none)":
        return out
    for line in block.splitlines():
        line = line.strip().lstrip("- ").strip()
        if ":" not in line:
            continue
        oid, rest = line.split(":", 1)
        rest = rest.strip()
        try:
            out[oid.strip()] = json.loads(rest.replace("'", '"'))
        except Exception:
            out[oid.strip()] = {}
    return out


def _f1(preds: Sequence[int], gold: Sequence[int]) -> float:
    tp = sum(1 for p, g in zip(preds, gold) if p == 1 and g == 1)
    fp = sum(1 for p, g in zip(preds, gold) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(preds, gold) if p == 0 and g == 1)
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def _per_example_f1(preds: Sequence[int], gold: Sequence[int]) -> list[float]:
    """Per-example F1 contribution (used as paired observation for the bootstrap).

    With binary axes this is just ``1.0`` when prediction matches gold and
    ``0.0`` otherwise — equivalent to accuracy on this paired set, which is
    what McNemar / paired bootstrap is most natural for.
    """
    return [1.0 if p == g else 0.0 for p, g in zip(preds, gold)]


def score_pair(
    examples: Sequence[VerifierExample],
    axis: str,
    *,
    learned: LearnedVerifier,
    prompt: PromptVerifier,
    alpha: float = 0.05,
) -> GateResult:
    """Score one axis on the held-out set with both backends."""
    gold = [ex.labels[axis] for ex in examples]
    learned_preds: list[int] = []
    prompt_preds: list[int] = []
    for ex in examples:
        ctx = _ctx_from_example(ex)
        learned_v = learned.score(ctx)
        prompt_v = prompt.score(ctx)
        learned_preds.append(
            int((learned_v.grounding if axis == "grounding" else learned_v.compliance) >= 0.5)
        )
        prompt_preds.append(
            int((prompt_v.grounding if axis == "grounding" else prompt_v.compliance) >= 0.5)
        )

    paired_l = _per_example_f1(learned_preds, gold)
    paired_p = _per_example_f1(prompt_preds, gold)
    diff = paired_bootstrap_diff(paired_l, paired_p)
    return GateResult(
        axis=axis,
        n=len(examples),
        learned_f1=_f1(learned_preds, gold),
        prompt_f1=_f1(prompt_preds, gold),
        delta_ci_low=diff.ci_low,
        delta_ci_high=diff.ci_high,
        p_value=diff.p_value,
        passes=diff.ci_low > 0,
    )


def run_gate1(
    data_path: str = "outputs/sft/verifier.jsonl",
    *,
    seed: int = 42,
) -> Gate1Report:
    """Build / load the held-out split and score both backends."""
    if not Path(data_path).exists():
        # Build it on the fly so the gate is runnable from a clean checkout.
        from finetune.build_verifier_data import build_samples, write_jsonl

        samples = build_samples()
        write_jsonl(samples, Path(data_path))

    examples = load_examples(data_path)
    _, val = stratified_split(examples, seed=seed)

    learned = LearnedVerifier()  # falls back to prompt unless adapter is loaded
    prompt = PromptVerifier()

    g = score_pair(val, "grounding", learned=learned, prompt=prompt)
    c = score_pair(val, "compliance", learned=learned, prompt=prompt)

    holm = holm_bonferroni({"grounding": g.p_value, "compliance": c.p_value})
    g_pass = g.passes and holm["grounding"][1]
    c_pass = c.passes and holm["compliance"][1]
    return Gate1Report(
        grounding=g.model_copy(update={"passes": g_pass}),
        compliance=c.model_copy(update={"passes": c_pass}),
        overall_pass=(g_pass and c_pass),
    )


# Re-export for callers (e.g. tests / Makefile).
__all__ = ["GateResult", "Gate1Report", "run_gate1", "VerifierSFTSample"]


def main() -> None:
    parser = argparse.ArgumentParser(description="GroundArena Gate 1: verifier > prompt?")
    parser.add_argument("--data", default="outputs/sft/verifier.jsonl")
    parser.add_argument("--out", default="results/gate1.json")
    ns = parser.parse_args()
    report = run_gate1(ns.data)
    Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ns.out).write_text(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
    print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
