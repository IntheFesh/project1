"""ColPali-style late-interaction retrieval over page images.

The real ColPali path (2407.01449) computes per-patch ColBERT embeddings of
the page image and a per-token query embedding, then ranks by MaxSim. Here we
keep an honest mock for off-GPU dev: the page is represented by its summary
text, the query embedding is a hashed bag-of-words, and ``rank`` mimics
late-interaction by taking ``max(token_score)`` over patches.

The interface is stable so the same call site (multimodal worker → visual
retrieval → verifier) is exercised in CI; the dense backend swaps in on the
GPU box without changing callers.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from agent.multimodal.worker import VisualObservation


class VisualHit(BaseModel):
    """A retrieved page + similarity score."""

    observation: VisualObservation
    score: float = Field(ge=0.0, le=1.0)
    snippet: str = ""


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"\W+", text.lower()) if t]


def _hash_vec(tokens: Sequence[str], dim: int = 32) -> list[float]:
    """A deterministic bag-of-hashes vector — fine for the off-GPU mock."""
    vec = [0.0] * dim
    for t in tokens:
        h = int(hashlib.md5(t.encode()).hexdigest(), 16) % dim
        vec[h] += 1.0
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


def _maxsim(query_tokens: Sequence[str], page_tokens: Sequence[str], dim: int = 32) -> float:
    """Mock late-interaction: per-query-token max similarity, averaged."""
    if not query_tokens or not page_tokens:
        return 0.0
    page_vecs = [_hash_vec([t], dim=dim) for t in page_tokens]
    total = 0.0
    for q in query_tokens:
        q_vec = _hash_vec([q], dim=dim)
        total += max(sum(q_v * p_v for q_v, p_v in zip(q_vec, p_vec)) for p_vec in page_vecs)
    return total / len(query_tokens)


class ColPaliMockIndex:
    """In-memory ColPali-style index over a set of ``VisualObservation`` pages.

    Identical interface to the real ColPali index — ``add`` then ``search``.
    """

    def __init__(self) -> None:
        self._pages: list[VisualObservation] = []

    def add(self, obs: VisualObservation) -> None:
        self._pages.append(obs)

    def search(self, query: str, top_k: int = 3) -> list[VisualHit]:
        q_tokens = _tokens(query)
        scored: list[VisualHit] = []
        for page in self._pages:
            p_tokens = _tokens(page.summary)
            score = _maxsim(q_tokens, p_tokens)
            scored.append(
                VisualHit(
                    observation=page,
                    score=min(1.0, max(0.0, score)),
                    snippet=page.summary[:120],
                )
            )
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]


def build_index(pages: Sequence[VisualObservation]) -> ColPaliMockIndex:
    """Convenience: build a mock ColPali index from a list of pages."""
    idx = ColPaliMockIndex()
    for page in pages:
        idx.add(page)
    return idx


def get_visual_index() -> ColPaliMockIndex:
    """Backend selector — currently mock-only; the env switch keeps the surface stable."""
    backend = os.environ.get("VISUAL_RAG_BACKEND", "mock").lower()
    if backend != "mock":
        raise NotImplementedError(
            f"visual rag backend {backend!r} requires the GPU dependencies (colpali-engine)"
        )
    return ColPaliMockIndex()
