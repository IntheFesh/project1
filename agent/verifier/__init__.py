"""GroundArena's learned verifier.

The verifier scores a proposed tool call along two axes:

* **grounding** — is the action supported by the retrieved citations (text or visual)?
* **compliance** — does the action obey written policy?

It is the project's *spine*: the same module is used as

1. the inference-time gate (``VerifierScorer.score`` -> ``VerifierVerdict.accept``),
2. the GRPO reward shaping term (``finetune.train_grpo.composite_reward``), and
3. the signal that drives the modality router (``agent.router.route``).

Two backends are provided:

* ``PromptVerifier`` — a deterministic rule + LLM-prompt fallback, used as the
  *prompt-baseline* ablation (the headline comparison "learned > prompt").
* ``LearnedVerifier`` — interface for a LoRA-fine-tuned Qwen3-4B scorer. Loads the
  adapter lazily; falls back to the prompt verifier when the adapter is unavailable so
  the whole graph runs off-GPU without crashing.
"""

from agent.verifier.scorer import (
    LearnedVerifier,
    PromptVerifier,
    VerifierBackend,
    VerifierScorer,
    VerifierVerdict,
    get_verifier,
)

__all__ = [
    "LearnedVerifier",
    "PromptVerifier",
    "VerifierBackend",
    "VerifierScorer",
    "VerifierVerdict",
    "get_verifier",
]
