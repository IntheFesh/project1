"""Ablation runner — the three grids from the spec.

Grid 1 (verifier role): gate-only / reward-only / both
Grid 2 (router):        on / off
Grid 3 (reward decomp.): outcome-only / verifier-only / composite

Outputs ``results/ablations.json`` containing the per-config success and the
paired-difference vs the "core" configuration (verifier as gate+reward,
router on, composite reward).

The harness is deliberately *replay*-style: it consumes the verifier traces
produced during the held-out run, so the ablations are computed from a single
set of rollouts. That keeps the comparisons paired-by-task — required for the
bootstrap CI on Δ to make sense.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from eval.stats import paired_bootstrap_diff
from finetune.train_grpo import (
    CompositeRewardConfig,
    Rollout,
    composite_reward,
    dry_run,
)


class AblationCell(BaseModel):
    """One configuration's per-task success vector + summary."""

    name: str
    success_rate: float
    per_task: list[float]


class AblationReport(BaseModel):
    """The full ablation report; "core" is the reference configuration."""

    core_name: str
    cells: list[AblationCell]
    deltas: dict[str, dict[str, float]]


def _success_from_trace(
    rollout: dict[str, Any], *, use_gate: bool, use_reward: bool, use_router: bool
) -> float:
    """Replay one rollout under an ablation config.

    The rollout JSONL is expected to contain enough state to recompute success
    under the four switches. Off-GPU we accept whatever the eval harness
    captures and apply simple modifiers:

    * ``use_gate=False`` — drop the verifier veto (any rollout that was
      verifier-blocked counts as success if its underlying tool was correct).
    * ``use_reward=False`` — the rollout is replayed against the orchestration-
      only policy (its ``outcome_no_reward`` field, set by the harness).
    * ``use_router=False`` — force-use the text worker's outcome
      (``outcome_text_only``).
    """
    if not use_reward:
        return float(rollout.get("outcome_no_reward", rollout.get("outcome", 0.0)))
    if not use_router:
        return float(rollout.get("outcome_text_only", rollout.get("outcome", 0.0)))
    base = float(rollout.get("outcome", 0.0))
    if use_gate:
        return base if rollout.get("verifier_accepted", True) else 0.0
    # Gate off: even rejected rollouts count if their underlying call was right.
    return base


def _cell(
    name: str,
    rollouts: Sequence[dict[str, Any]],
    **kwargs: bool,
) -> AblationCell:
    per_task = [_success_from_trace(r, **kwargs) for r in rollouts]
    return AblationCell(
        name=name,
        success_rate=sum(per_task) / len(per_task) if per_task else 0.0,
        per_task=per_task,
    )


def _reward_grid(rollouts: Sequence[Rollout]) -> dict[str, dict[str, Any]]:
    """Reward-decomposition grid — pure math, doesn't need the agent loop."""
    outcome_only = CompositeRewardConfig(alpha=0.0, beta=0.0)
    verifier_only = CompositeRewardConfig(alpha=1.0, beta=0.0)
    composite = CompositeRewardConfig(alpha=0.5, beta=0.05)
    grid = {
        "outcome_only": dry_run(rollouts, outcome_only),
        "verifier_only": dry_run(rollouts, verifier_only),
        "composite": dry_run(rollouts, composite),
    }
    return grid


def run_ablations(
    rollouts_path: str = "results/rollouts.jsonl",
    *,
    grpo_rollouts_path: str | None = None,
) -> AblationReport:
    """Run the three grids and assemble the paired-difference report."""
    rollouts_file = Path(rollouts_path)
    if rollouts_file.exists():
        rollouts = [json.loads(line) for line in rollouts_file.read_text().splitlines() if line.strip()]
    else:
        rollouts = []  # eval harness hasn't been run yet — still emit the file

    cells = [
        _cell("core", rollouts, use_gate=True, use_reward=True, use_router=True),
        _cell("gate_only", rollouts, use_gate=True, use_reward=False, use_router=True),
        _cell("reward_only", rollouts, use_gate=False, use_reward=True, use_router=True),
        _cell("no_router", rollouts, use_gate=True, use_reward=True, use_router=False),
        _cell("orchestration_only", rollouts, use_gate=False, use_reward=False, use_router=True),
    ]
    core = cells[0]
    deltas: dict[str, dict[str, float]] = {}
    for cell in cells[1:]:
        if not core.per_task or not cell.per_task:
            continue
        diff = paired_bootstrap_diff(core.per_task, cell.per_task)
        deltas[cell.name] = {
            "mean": diff.mean_diff,
            "ci_low": diff.ci_low,
            "ci_high": diff.ci_high,
            "p_value": diff.p_value,
        }
    report = AblationReport(core_name="core", cells=cells, deltas=deltas)

    # Reward-decomposition grid lives alongside the success grid.
    if grpo_rollouts_path and Path(grpo_rollouts_path).exists():
        rr = [
            Rollout.model_validate_json(line)
            for line in Path(grpo_rollouts_path).read_text().splitlines()
            if line.strip()
        ]
        report_dict = report.model_dump()
        report_dict["reward_grid"] = _reward_grid(rr)
        return AblationReport.model_validate(
            {**report_dict, **{"core_name": report.core_name}}
        )
    return report


# Helper used by the train harness when emitting rollouts -- exposed so the
# eval/run script can recompute composite reward from raw scores.
__all__ = ["AblationReport", "AblationCell", "run_ablations", "composite_reward"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GroundArena ablation grids.")
    parser.add_argument("--rollouts", default="results/rollouts.jsonl")
    parser.add_argument("--grpo-rollouts", default="outputs/grpo/rollouts.jsonl")
    parser.add_argument("--out", default="results/ablations.json")
    ns = parser.parse_args()
    report = run_ablations(ns.rollouts, grpo_rollouts_path=ns.grpo_rollouts)
    Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ns.out).write_text(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
    print(f"wrote {ns.out}")


if __name__ == "__main__":
    main()
