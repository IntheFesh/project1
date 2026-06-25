"""Verifier-driven router: pick the text or multimodal worker for the next step.

The router is intentionally *not* a separate learned head. It reads the
verifier's grounding score / uncertainty (the spine signal) plus a couple of
cheap task signals (does the request mention an image? is visual evidence
already attached?) and emits a routing decision.

Keeping the router downstream of the verifier is the structural argument behind
section 3 of ``docs/GROUNDARENA_PLAN.md`` — one learned component, three roles.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from agent.verifier import VerifierVerdict


class Modality(StrEnum):
    """Where the next agent step should run."""

    TEXT = "text"
    MULTIMODAL = "multimodal"


_VISUAL_KEYWORDS: tuple[str, ...] = (
    "截图",
    "图片",
    "图像",
    "PDF",
    "pdf",
    "扫描件",
    "发票图",
    "screenshot",
    "image",
    "figure",
    "page",
)
_FILE_RE = re.compile(r"\b\w+\.(?:png|jpe?g|gif|pdf|tiff?|bmp)\b", re.IGNORECASE)


class RouteDecision(BaseModel):
    """Routing decision + the reason chain (kept for eval / debugging)."""

    modality: Modality
    confidence: float
    reasons: list[str]

    @property
    def is_multimodal(self) -> bool:
        return self.modality is Modality.MULTIMODAL


def _has_visual_cue(text: str) -> bool:
    if _FILE_RE.search(text):
        return True
    lowered = text.lower()
    return any(kw.lower() in lowered for kw in _VISUAL_KEYWORDS)


def route(
    user_text: str,
    verdict: VerifierVerdict | None,
    *,
    visual_evidence: list[dict[str, Any]] | None = None,
    grounding_floor: float = 0.4,
    uncertainty_ceiling: float = 0.7,
) -> RouteDecision:
    """Decide the modality for the next worker step.

    Escalate to multimodal when ALL of:

    * the user request mentions an image / file / page, OR visual evidence is
      already attached;
    * the verifier's text grounding score is below ``grounding_floor`` OR its
      uncertainty exceeds ``uncertainty_ceiling`` (i.e. text-only verification
      isn't confident enough).

    The first condition alone is necessary (we never escalate when there is no
    visual evidence to ground); the second is what makes the router *driven by*
    the verifier rather than a hand-coded heuristic.
    """
    reasons: list[str] = []
    visual_cue = _has_visual_cue(user_text) or bool(visual_evidence)
    if not visual_cue:
        reasons.append("no visual cue in request or context")
        return RouteDecision(
            modality=Modality.TEXT, confidence=0.95, reasons=reasons
        )

    if verdict is None:
        reasons.append("visual cue with no verifier verdict yet → default multimodal")
        return RouteDecision(
            modality=Modality.MULTIMODAL, confidence=0.6, reasons=reasons
        )

    grounding_weak = verdict.grounding < grounding_floor
    uncertain = verdict.uncertainty > uncertainty_ceiling
    if grounding_weak or uncertain:
        reasons.append(
            f"verifier signal weak (grounding={verdict.grounding:.2f},"
            f" uncertainty={verdict.uncertainty:.2f})"
        )
        confidence = max(0.0, 1.0 - verdict.grounding)
        return RouteDecision(
            modality=Modality.MULTIMODAL, confidence=confidence, reasons=reasons
        )

    reasons.append(
        f"visual cue present but verifier confident (grounding={verdict.grounding:.2f})"
    )
    return RouteDecision(
        modality=Modality.TEXT, confidence=verdict.grounding, reasons=reasons
    )
