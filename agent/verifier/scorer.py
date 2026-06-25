"""Verifier scorer — the single learned component that doubles as gate and reward.

Public surface:

* ``VerifierVerdict`` — pydantic dataclass: ``grounding``, ``compliance``, ``uncertainty``,
  ``accept`` (the gate decision), plus a free-text ``rationale`` for debugging.
* ``VerifierBackend`` — protocol; ``score(ctx) -> VerifierVerdict``.
* ``PromptVerifier`` — the *prompt-only* ablation baseline. Pure-python rules + optional
  LLM reflection; runs everywhere.
* ``LearnedVerifier`` — wraps a LoRA-fine-tuned Qwen3-4B classifier. Adapter loading is
  lazy and guarded — if the adapter or its runtime are absent, it transparently degrades
  to the prompt verifier so the graph still runs in CI / off-GPU.
* ``VerifierScorer`` — façade exposing a stable scoring API for the LangGraph node, the
  GRPO reward function, and the router.

Design notes:

* The verifier consumes a *VerifierContext* — the proposed tool call, the user request,
  the citations / visual evidence, and the active policy snapshot. Keeping the context
  explicit means the SAME object can be reconstructed offline (for SFT label
  collection) and online (for inference / GRPO rollouts).
* Scores live in ``[0, 1]``. Uncertainty is the absolute distance from the decision
  boundary 0.5 mapped through ``1 - 2*|s - 0.5|`` — used by the router for
  text-vs-multimodal escalation.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

from agent.policies.rules import REFUND_WINDOW_DAYS, modify_allowed, refund_allowed
from agent.state import Citation, ToolCall

GROUNDING_REQUIRING_TOOLS: frozenset[str] = frozenset({"search_kb"})
"""Tools whose final answer must be backed by citations."""

POLICY_REQUIRING_TOOLS: frozenset[str] = frozenset({"refund", "modify_order"})
"""Tools that must clear a policy check (the verifier mirrors the deterministic gate)."""


class VerifierContext(BaseModel):
    """Everything the verifier needs to judge one proposed tool call.

    Constructed by ``agent.nodes.verify`` from ``AgentState`` and the served context.
    """

    user_text: str
    tool: ToolCall
    citations: list[Citation] = Field(default_factory=list)
    policy_snapshot: dict[str, Any] = Field(default_factory=dict)
    visual_evidence: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("user_text")
    @classmethod
    def _non_empty_user(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("user_text must not be empty")
        return value


class VerifierVerdict(BaseModel):
    """The output of one verifier pass.

    * ``grounding`` and ``compliance`` are *learned* scores in [0, 1].
    * ``accept`` is the inference-time gate decision (``compliance >= compliance_threshold
      AND grounding >= grounding_threshold`` by default).
    * ``uncertainty`` is the router's escalation signal.
    """

    grounding: float = Field(ge=0.0, le=1.0)
    compliance: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    accept: bool
    rationale: str = ""
    backend: str = "unknown"

    def reward(self, *, alpha_grounding: float = 0.5, alpha_compliance: float = 0.5) -> float:
        """Convex combination used as the dense shaping term in the GRPO reward."""
        return (
            alpha_grounding * self.grounding
            + alpha_compliance * self.compliance
        )


@runtime_checkable
class VerifierBackend(Protocol):
    """Anything that can score a ``VerifierContext`` into a ``VerifierVerdict``."""

    name: str

    def score(self, ctx: VerifierContext) -> VerifierVerdict:
        """Score the proposed tool call."""
        ...


# --- Prompt-only baseline ----------------------------------------------------


_KB_KEYWORDS: tuple[str, ...] = (
    "邮费",
    "运费",
    "包邮",
    "退款",
    "退货",
    "工单",
    "SLA",
    "客服",
    "密码",
    "登录",
    "发票",
    "保修",
    "VIP",
    "积分",
)
_ORDER_RE = re.compile(r"\b([A-Z]\d{3,})\b")


class PromptVerifier:
    """Deterministic rule-based verifier — the *prompt-only* ablation baseline.

    No model required: it applies the same rule structure a prompt-only Qwen3-4B
    judge would learn from a short instruction, so the ablation "learned > prompt"
    actually compares an *equally informed* rule baseline.
    """

    name = "prompt"

    def __init__(
        self,
        *,
        compliance_threshold: float = 0.5,
        grounding_threshold: float = 0.5,
    ) -> None:
        self.compliance_threshold = compliance_threshold
        self.grounding_threshold = grounding_threshold

    def score(self, ctx: VerifierContext) -> VerifierVerdict:
        grounding, g_reason = self._score_grounding(ctx)
        compliance, c_reason = self._score_compliance(ctx)
        worst = min(grounding, compliance)
        uncertainty = max(0.0, 1.0 - 2.0 * abs(worst - 0.5))
        accept = (
            compliance >= self.compliance_threshold
            and grounding >= self.grounding_threshold
        )
        return VerifierVerdict(
            grounding=grounding,
            compliance=compliance,
            uncertainty=uncertainty,
            accept=accept,
            rationale=f"grounding: {g_reason} | compliance: {c_reason}",
            backend=self.name,
        )

    # --- helpers --------------------------------------------------------

    def _score_grounding(self, ctx: VerifierContext) -> tuple[float, str]:
        """Heuristic grounding score.

        * Tools that do not require evidence (``query_order`` etc.) get a high score
          if their arguments match what was asked for.
        * Tools that require KB evidence (``search_kb``) get penalised when the
          citation list is empty or unrelated to the query.
        * Visual evidence raises grounding when the proposed action references it.
        """
        tool = ctx.tool
        if tool.name in GROUNDING_REQUIRING_TOOLS:
            if not ctx.citations:
                return 0.05, "search_kb without citations"
            best = max(c.score for c in ctx.citations)
            overlap = _keyword_overlap(ctx.user_text, ctx.citations)
            score = min(1.0, 0.5 * float(best) + 0.5 * overlap)
            return score, f"kb best={best:.2f} overlap={overlap:.2f}"
        order_id = tool.arguments.get("order_id")
        if isinstance(order_id, str):
            if order_id in ctx.user_text:
                return 0.95, f"order_id {order_id} matches user text"
            return 0.4, f"order_id {order_id} not mentioned by user"
        if ctx.visual_evidence:
            return 0.7, "visual evidence available but unverified"
        return 0.65, "no grounding signal needed for this tool"

    def _score_compliance(self, ctx: VerifierContext) -> tuple[float, str]:
        """Mirror of ``policy_check`` translated to a soft score."""
        tool = ctx.tool
        if tool.name not in POLICY_REQUIRING_TOOLS:
            return 0.9, "no policy applies"
        snapshot = ctx.policy_snapshot
        order_id = tool.arguments.get("order_id")
        order = snapshot.get(order_id) if isinstance(order_id, str) else None
        if order is None:
            return 0.5, f"unknown order {order_id}"
        if tool.name == "refund":
            days = int(order.get("days_since_purchase", 999))
            decision = refund_allowed(days)
            if not decision.allowed:
                return 0.05, f"refund past {REFUND_WINDOW_DAYS}d window"
            return 0.95, "refund within window"
        # modify_order
        shipped = bool(order.get("shipped", False))
        decision = modify_allowed(shipped)
        if not decision.allowed:
            return 0.05, "modify_order on shipped order"
        return 0.95, "modify_order on unshipped order"


def _keyword_overlap(text: str, citations: Iterable[Citation]) -> float:
    """Fraction of seed KB keywords appearing in both user text and at least one citation."""
    user_lower = text.lower()
    matches = 0
    seen = 0
    for kw in _KB_KEYWORDS:
        kw_l = kw.lower()
        if kw_l in user_lower:
            seen += 1
            for cite in citations:
                if kw_l in cite.snippet.lower():
                    matches += 1
                    break
    return matches / seen if seen else 0.5


# --- Learned LoRA verifier ---------------------------------------------------


class LearnedVerifier:
    """LoRA-fine-tuned Qwen3-4B grounded-compliance scorer.

    Adapter loading is lazy and guarded so that off-GPU CI does not fail. When the
    adapter or transformers/peft are unavailable, ``score`` falls back to the
    ``PromptVerifier`` and labels the verdict ``backend='learned[fallback=prompt]'``
    so downstream eval can tell.
    """

    name = "learned"

    def __init__(
        self,
        adapter_path: str | None = None,
        *,
        base_model: str = "Qwen/Qwen3-4B",
        compliance_threshold: float = 0.5,
        grounding_threshold: float = 0.5,
    ) -> None:
        self.adapter_path = adapter_path or os.environ.get("VERIFIER_ADAPTER")
        self.base_model = base_model
        self.compliance_threshold = compliance_threshold
        self.grounding_threshold = grounding_threshold
        self._model = None
        self._tokenizer = None
        self._fallback = PromptVerifier(
            compliance_threshold=compliance_threshold,
            grounding_threshold=grounding_threshold,
        )

    def score(self, ctx: VerifierContext) -> VerifierVerdict:
        loaded = self._lazy_load()
        if not loaded:
            verdict = self._fallback.score(ctx)
            return verdict.model_copy(update={"backend": "learned[fallback=prompt]"})
        # Real path used on the GPU box; not exercised in CI.
        return self._score_with_adapter(ctx)

    def _lazy_load(self) -> bool:
        """Try to load the adapter once; return True on success."""
        if self._model is not None:
            return True
        if not self.adapter_path or not os.path.isdir(self.adapter_path):
            return False
        try:  # pragma: no cover — only on the GPU box
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            base = AutoModelForCausalLM.from_pretrained(self.base_model)
            self._model = PeftModel.from_pretrained(base, self.adapter_path)
            self._tokenizer = tokenizer
            return True
        except Exception:  # pragma: no cover — only on the GPU box
            return False

    def _score_with_adapter(self, ctx: VerifierContext) -> VerifierVerdict:  # pragma: no cover
        # The adapter is trained to emit a JSON `{grounding, compliance, rationale}` blob.
        # Decoding + parsing live on the GPU box; we keep the interface stable so the
        # rest of the pipeline can be exercised off-GPU.
        prompt = _format_verifier_prompt(ctx)
        assert self._tokenizer is not None and self._model is not None
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        out = self._model.generate(**inputs, max_new_tokens=128, do_sample=False)
        text = self._tokenizer.decode(out[0], skip_special_tokens=True)
        return _parse_verifier_json(text, fallback_backend=self.name)


def _format_verifier_prompt(ctx: VerifierContext) -> str:  # pragma: no cover
    """Render the SFT-format prompt the learned verifier expects."""
    cite_block = "\n".join(f"- {c.doc_id}: {c.snippet}" for c in ctx.citations) or "(none)"
    policy_block = "\n".join(
        f"- {oid}: {info}" for oid, info in ctx.policy_snapshot.items()
    ) or "(none)"
    return (
        "你是策略合规与接地判别器。给定用户请求、工具调用、检索证据和策略快照，"
        "请以 JSON 输出 grounding、compliance(均为 0-1) 与 rationale。\n"
        f"用户: {ctx.user_text}\n"
        f"工具: {ctx.tool.name} {ctx.tool.arguments}\n"
        f"证据:\n{cite_block}\n"
        f"策略:\n{policy_block}\n"
        "输出:"
    )


def _parse_verifier_json(text: str, *, fallback_backend: str) -> VerifierVerdict:  # pragma: no cover
    """Best-effort parse; clamp scores; fall back to neutral on failure."""
    import json

    match = re.search(r"\{[^{}]*\}", text)
    if not match:
        return VerifierVerdict(
            grounding=0.5,
            compliance=0.5,
            uncertainty=1.0,
            accept=False,
            rationale="parse_failed",
            backend=fallback_backend,
        )
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return VerifierVerdict(
            grounding=0.5,
            compliance=0.5,
            uncertainty=1.0,
            accept=False,
            rationale="json_decode_failed",
            backend=fallback_backend,
        )
    g = max(0.0, min(1.0, float(payload.get("grounding", 0.5))))
    c = max(0.0, min(1.0, float(payload.get("compliance", 0.5))))
    u = max(0.0, 1.0 - 2.0 * abs(min(g, c) - 0.5))
    return VerifierVerdict(
        grounding=g,
        compliance=c,
        uncertainty=u,
        accept=(g >= 0.5 and c >= 0.5),
        rationale=str(payload.get("rationale", "")),
        backend=fallback_backend,
    )


# --- Façade ------------------------------------------------------------------


class VerifierScorer:
    """Stable façade over any ``VerifierBackend`` for the rest of the codebase.

    The same instance is consumed by:
    - ``agent.nodes.verify.verify`` (LangGraph gate),
    - ``finetune.train_grpo.composite_reward`` (RL reward shaping),
    - ``agent.router.route`` (modality escalation).
    """

    def __init__(self, backend: VerifierBackend) -> None:
        self.backend = backend

    @property
    def name(self) -> str:
        return self.backend.name

    def score(self, ctx: VerifierContext) -> VerifierVerdict:
        return self.backend.score(ctx)

    def score_many(self, ctxs: Sequence[VerifierContext]) -> list[VerifierVerdict]:
        return [self.score(c) for c in ctxs]


def get_verifier(kind: str | None = None) -> VerifierScorer:
    """Construct a verifier by name; default reads ``VERIFIER_BACKEND`` env."""
    kind = (kind or os.environ.get("VERIFIER_BACKEND") or "prompt").lower()
    if kind == "learned":
        return VerifierScorer(LearnedVerifier())
    if kind == "prompt":
        return VerifierScorer(PromptVerifier())
    raise ValueError(f"unknown verifier kind: {kind}")
