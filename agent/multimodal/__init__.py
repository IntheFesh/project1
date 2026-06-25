"""Multimodal worker (Qwen2.5-VL) — the breadth-tier complement to the text worker.

Tied into the core verifier: the SAME ``VerifierScorer`` scores visual grounding
("did the action reference the correct region of the screenshot/PDF?"), so the
multimodal worker is not a bolt-on — it is the same training signal applied to
a different modality.

The ``VLWorker`` adapter loading is deliberately lazy / guarded so CI passes
without ``transformers``-vision dependencies. The ``MockVLWorker`` is a
deterministic stand-in used everywhere except the GPU box.
"""

from agent.multimodal.worker import (
    MockVLWorker,
    VisualAction,
    VisualObservation,
    VLWorker,
    VLWorkerProtocol,
    get_vl_worker,
)

__all__ = [
    "MockVLWorker",
    "VLWorker",
    "VLWorkerProtocol",
    "VisualAction",
    "VisualObservation",
    "get_vl_worker",
]
