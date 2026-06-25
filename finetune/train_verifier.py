"""LoRA SFT for the GroundArena verifier (Qwen3-4B).

Same shape as ``train_lora.py`` for the worker, but:

* targets the 4B verifier base,
* loss is computed over the JSON ``{grounding, compliance, rationale}`` blob,
* the *labels* (binary grounding/compliance gold) are kept in the dataset so
  Gate 1 (``eval/gate1_verifier.py``) can score the trained adapter against
  the prompt-only baseline on a held-out paired set.

Like ``train_grpo.train``, the heavy ``train()`` entrypoint is guarded so
nobody starts a GPU run by accident; the data + tokenization helpers are
unguarded and tested.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

DEFAULT_DATA = "outputs/sft/verifier.jsonl"
DEFAULT_OUT = "outputs/adapters/verifier-qwen3-4b"
DEFAULT_BASE = "Qwen/Qwen3-4B"


class VerifierExample(BaseModel):
    """Mirror of ``VerifierSFTSample`` after re-loading from disk."""

    prompt: str
    completion: dict[str, Any]
    labels: dict[str, int]
    source: str


def load_examples(path: str | Path) -> list[VerifierExample]:
    rows: list[VerifierExample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(VerifierExample.model_validate_json(line))
    return rows


def render_chat(example: VerifierExample) -> list[dict[str, str]]:
    """Render a sample as a chat-format conversation for SFT loss masking."""
    return [
        {"role": "system", "content": "你是策略合规与接地判别器；按 JSON 输出。"},
        {"role": "user", "content": example.prompt},
        {
            "role": "assistant",
            "content": json.dumps(example.completion, ensure_ascii=False),
        },
    ]


def stratified_split(
    examples: Sequence[VerifierExample],
    *,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[VerifierExample], list[VerifierExample]]:
    """Split keeping balanced grounding × compliance cells across train/val.

    Gate 1 measures the verifier on a *paired* held-out set, so val sampling
    must keep both axes represented in either side of the split.
    """
    rng = random.Random(seed)
    buckets: dict[tuple[int, int], list[VerifierExample]] = {}
    for ex in examples:
        key = (ex.labels["grounding"], ex.labels["compliance"])
        buckets.setdefault(key, []).append(ex)

    train: list[VerifierExample] = []
    val: list[VerifierExample] = []
    for items in buckets.values():
        shuffled = items.copy()
        rng.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * val_frac)) if shuffled else 0
        val.extend(shuffled[:n_val])
        train.extend(shuffled[n_val:])
    return train, val


def _build_trl_trainer(  # pragma: no cover — GPU only
    *,
    base_model: str,
    train_rows: list[VerifierExample],
    val_rows: list[VerifierExample],
    output_dir: str,
) -> Any:
    from trl import SFTConfig, SFTTrainer  # type: ignore

    args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        num_train_epochs=2,
        max_length=2048,
        assistant_only_loss=True,
    )
    return SFTTrainer(
        model=base_model,
        args=args,
        train_dataset=[{"messages": render_chat(r)} for r in train_rows],
        eval_dataset=[{"messages": render_chat(r)} for r in val_rows],
    )


def train(
    *,
    data_path: str = DEFAULT_DATA,
    base_model: str = DEFAULT_BASE,
    output_dir: str = DEFAULT_OUT,
) -> None:
    """Run verifier SFT. Guarded by ``GROUNDARENA_ALLOW_TRAIN=1``."""
    if os.environ.get("GROUNDARENA_ALLOW_TRAIN") != "1":
        raise NotImplementedError(
            "Verifier SFT is gated: set GROUNDARENA_ALLOW_TRAIN=1 to allow the run. "
            "(QLoRA on Qwen3-4B, ~1 GPU-hour on the 48 GB box.)"
        )
    examples = load_examples(data_path)
    if not examples:
        raise ValueError(f"no examples at {data_path}; run build_verifier_data first")
    train_rows, val_rows = stratified_split(examples)
    trainer = _build_trl_trainer(  # pragma: no cover
        base_model=base_model,
        train_rows=train_rows,
        val_rows=val_rows,
        output_dir=output_dir,
    )
    trainer.train()


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT the GroundArena verifier.")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--base", default=DEFAULT_BASE)
    ns = parser.parse_args()
    train(data_path=ns.data, base_model=ns.base, output_dir=ns.out)


if __name__ == "__main__":
    main()
