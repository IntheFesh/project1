"""Tests for the composite GRPO reward + retrieved-token masking + advantages."""

from __future__ import annotations

import pytest

from finetune.train_grpo import (
    CompositeRewardConfig,
    Rollout,
    composite_reward,
    dry_run,
    group_advantages,
    masked_logprob_sum,
    train,
    verifiable_reward,
)


def test_outcome_only_when_alpha_zero_beta_zero() -> None:
    cfg = CompositeRewardConfig(alpha=0.0, beta=0.0)
    r = composite_reward(outcome=1.0, grounding=0.2, compliance=0.2, kl=0.5, config=cfg)
    assert r == 1.0


def test_kl_penalty_reduces_reward() -> None:
    cfg = CompositeRewardConfig(alpha=0.5, beta=0.1)
    no_kl = composite_reward(outcome=1.0, grounding=0.8, compliance=0.8, kl=0.0, config=cfg)
    with_kl = composite_reward(outcome=1.0, grounding=0.8, compliance=0.8, kl=2.0, config=cfg)
    assert with_kl < no_kl
    assert pytest.approx(no_kl - with_kl, rel=1e-6) == 0.2


def test_verifier_shaping_increases_reward() -> None:
    cfg = CompositeRewardConfig(alpha=0.5, beta=0.0)
    low = composite_reward(outcome=0.0, grounding=0.0, compliance=0.0, kl=0.0, config=cfg)
    high = composite_reward(outcome=0.0, grounding=1.0, compliance=1.0, kl=0.0, config=cfg)
    assert high > low
    assert high - low == pytest.approx(0.5)


def test_composite_reward_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        composite_reward(outcome=1.2, grounding=0.5, compliance=0.5, kl=0.0)
    with pytest.raises(ValueError):
        composite_reward(outcome=0.5, grounding=0.5, compliance=0.5, kl=-1.0)


def test_masked_logprob_drops_retrieved_tokens() -> None:
    logprobs = [-1.0, -2.0, -3.0, -4.0]
    mask = [False, True, False, True]  # tokens 1 and 3 came from a tool
    assert masked_logprob_sum(logprobs, mask) == -1.0 + -3.0


def test_masked_logprob_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        masked_logprob_sum([-1.0, -2.0], [False])


def test_group_advantages_zero_mean_unit_variance() -> None:
    advs = group_advantages([1.0, 2.0, 3.0, 4.0])
    assert pytest.approx(sum(advs), abs=1e-6) == 0.0
    # spread positive and negative
    assert min(advs) < 0 < max(advs)


def test_group_advantages_handles_empty() -> None:
    assert group_advantages([]) == []


def test_dry_run_returns_summary_shape() -> None:
    rollouts = [
        Rollout(prompt="p1", completion="c1", outcome=1.0, grounding=0.8, compliance=0.9, kl=0.1),
        Rollout(prompt="p2", completion="c2", outcome=0.0, grounding=0.2, compliance=0.4, kl=0.0),
    ]
    summary = dry_run(rollouts)
    assert {"rewards", "advantages", "mean_outcome", "mean_grounding", "mean_compliance", "mean_kl", "config"} <= set(summary)
    assert len(summary["rewards"]) == 2
    assert len(summary["advantages"]) == 2


def test_verifiable_reward_zero_on_policy_violation() -> None:
    assert verifiable_reward(tool_correct=True, args_valid=True, policy_ok=False) == 0.0


def test_train_is_gated_off() -> None:
    with pytest.raises(NotImplementedError):
        train()


def test_invalid_split_rejected() -> None:
    with pytest.raises(ValueError):
        CompositeRewardConfig(alpha_grounding=0.7, alpha_compliance=0.7)
    with pytest.raises(ValueError):
        CompositeRewardConfig(alpha=-0.1)
