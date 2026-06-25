"""Qwen2.5-VL multimodal worker — interface + deterministic mock.

The worker proposes a *visual action*: a ``ToolCall`` augmented with the page id
and bounding box of the region the action is anchored to. That region is what
the verifier scores for visual grounding.
"""

from __future__ import annotations

import os
import re
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from agent.state import ToolCall

_ORDER_RE = re.compile(r"\b([A-Z]\d{3,})\b")


class VisualObservation(BaseModel):
    """One page of visual evidence (screenshot or rendered PDF page)."""

    doc_id: str
    page: int = 0
    image_path: str | None = None
    width: int = 0
    height: int = 0
    summary: str = ""


class VisualAction(BaseModel):
    """A multimodal tool proposal anchored to a visual region.

    ``region`` is ``(x0, y0, x1, y1)`` in pixel coordinates of the source page;
    the verifier checks that the action's arguments are consistent with the
    text inside ``region`` (in the real path, via ColPali-style late
    interaction; in the mock, via the page summary).
    """

    tool: ToolCall
    doc_id: str
    page: int = 0
    region: tuple[int, int, int, int] = (0, 0, 0, 0)
    rationale: str = ""


@runtime_checkable
class VLWorkerProtocol(Protocol):
    """Any backend that can produce a ``VisualAction`` from text + images."""

    name: str

    def propose(
        self, user_text: str, observations: list[VisualObservation]
    ) -> VisualAction:
        ...


class MockVLWorker:
    """Deterministic stand-in used for CI and off-GPU development.

    Rule of thumb (mirrors the scripted text client): look at the page summary
    for an order id; if it matches a candidate in the user text, propose
    ``query_order`` anchored to that page. Otherwise propose ``search_kb`` over
    the page summary.
    """

    name = "mock-vl"

    def propose(
        self, user_text: str, observations: list[VisualObservation]
    ) -> VisualAction:
        target = observations[0] if observations else VisualObservation(doc_id="none")
        order_match = _ORDER_RE.search(user_text) or _ORDER_RE.search(target.summary)
        if order_match:
            return VisualAction(
                tool=ToolCall(name="query_order", arguments={"order_id": order_match.group(1)}),
                doc_id=target.doc_id,
                page=target.page,
                region=(0, 0, target.width or 100, target.height or 100),
                rationale=f"order id {order_match.group(1)} found on {target.doc_id}",
            )
        return VisualAction(
            tool=ToolCall(
                name="search_kb",
                arguments={"query": target.summary or user_text, "top_k": 3},
            ),
            doc_id=target.doc_id,
            page=target.page,
            region=(0, 0, target.width or 100, target.height or 100),
            rationale="no order id on page; falling back to KB search",
        )


class VLWorker:
    """Qwen2.5-VL adapter wrapper. Lazy load, fallback to ``MockVLWorker``."""

    name = "qwen-vl"

    def __init__(
        self,
        adapter_path: str | None = None,
        *,
        base_model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    ) -> None:
        self.adapter_path = adapter_path or os.environ.get("VL_ADAPTER")
        self.base_model = base_model
        self._model = None
        self._processor = None
        self._fallback = MockVLWorker()

    def propose(
        self, user_text: str, observations: list[VisualObservation]
    ) -> VisualAction:
        if not self._lazy_load():
            return self._fallback.propose(user_text, observations)
        return self._propose_with_model(user_text, observations)  # pragma: no cover

    def _lazy_load(self) -> bool:
        if self._model is not None:
            return True
        if not self.adapter_path or not os.path.isdir(self.adapter_path):
            return False
        try:  # pragma: no cover
            from peft import PeftModel
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            processor = AutoProcessor.from_pretrained(self.base_model)
            base = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.base_model)
            self._model = PeftModel.from_pretrained(base, self.adapter_path)
            self._processor = processor
            return True
        except Exception:
            return False

    def _propose_with_model(  # pragma: no cover
        self,
        user_text: str,
        observations: list[VisualObservation],
    ) -> VisualAction:
        # Real path lives on the GPU box; the structure is identical to the
        # mock — predict {tool_name, args, page, region} as JSON.
        raise NotImplementedError("ran VLWorker without an adapter loaded")


def get_vl_worker(kind: str | None = None) -> VLWorkerProtocol:
    """Pick a multimodal worker; default reads ``VL_WORKER`` env."""
    kind = (kind or os.environ.get("VL_WORKER") or "mock").lower()
    if kind == "mock":
        return MockVLWorker()
    if kind == "qwen":
        return VLWorker()
    raise ValueError(f"unknown VL worker: {kind}")


def detect_visual_evidence(payload: dict[str, Any] | None) -> list[VisualObservation]:
    """Parse an incoming request payload's ``visual_evidence`` list into models."""
    if not payload:
        return []
    raw = payload.get("visual_evidence") or []
    out: list[VisualObservation] = []
    for item in raw:
        try:
            out.append(VisualObservation.model_validate(item))
        except Exception:
            continue
    return out
