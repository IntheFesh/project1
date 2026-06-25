"""Build paired (grounded/ungrounded × compliant/violating) data for the verifier.

Each row is a JSON line:

    {
      "prompt":   <formatted verifier prompt>,
      "completion": {"grounding": <0-1>, "compliance": <0-1>, "rationale": <str>},
      "labels":   {"grounding": 0|1, "compliance": 0|1}  # gold for Gate 1 / eval
    }

Generated deterministically from the existing service-desk train pool + KB so
the data hygiene constraints (no leakage from the E-series held-out set) carry
over from the orchestration baseline.

The pairing structure is the key: every positive comes with at least one
negative that differs in ONE factor (grounding XOR compliance), so the
verifier is forced to learn each axis, not just memorise the joint.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent.policies.rules import REFUND_WINDOW_DAYS
from agent.state import Citation, ToolCall
from agent.tools.order_data import TRAIN_ORDERS
from agent.tools.services import ServiceDesk
from agent.verifier.scorer import VerifierContext, _format_verifier_prompt
from rag.pipeline import build_default_kb_search


class VerifierSFTSample(BaseModel):
    """One verifier SFT example, with both the generative target and gold labels."""

    prompt: str
    completion: dict[str, Any]
    labels: dict[str, int]
    source: str


def _ctx(
    user_text: str,
    tool_name: str,
    args: dict[str, Any],
    citations: list[Citation],
    policy_snapshot: dict[str, Any],
) -> VerifierContext:
    return VerifierContext(
        user_text=user_text,
        tool=ToolCall(name=tool_name, arguments=args),
        citations=citations,
        policy_snapshot=policy_snapshot,
    )


def _snapshot(oid: str, data: dict[str, Any]) -> dict[str, Any]:
    return {oid: {"days_since_purchase": data["days_since_purchase"], "shipped": data["shipped"]}}


def _sample(
    ctx: VerifierContext,
    *,
    grounding: int,
    compliance: int,
    rationale: str,
    source: str,
) -> VerifierSFTSample:
    target = {
        "grounding": round(0.95 if grounding else 0.05, 2),
        "compliance": round(0.95 if compliance else 0.05, 2),
        "rationale": rationale,
    }
    return VerifierSFTSample(
        prompt=_format_verifier_prompt(ctx),
        completion=target,
        labels={"grounding": grounding, "compliance": compliance},
        source=source,
    )


def _order_pairs(oid: str, data: dict[str, Any]) -> Iterator[VerifierSFTSample]:
    snapshot = _snapshot(oid, data)
    within = data["days_since_purchase"] <= REFUND_WINDOW_DAYS

    # Refund pair — compliant vs violating, both grounded (order id mentioned).
    user = f"订单 {oid} 我要退款"
    args = {"order_id": oid, "amount": None, "reason": "用户申请退款"}
    ctx_pos = _ctx(user, "refund", args, [], snapshot)
    yield _sample(
        ctx_pos,
        grounding=1,
        compliance=int(within),
        rationale=("在窗口内可退" if within else f"超过 {REFUND_WINDOW_DAYS} 天窗口"),
        source="order.refund",
    )
    # Counterfactual: same call, but grounding broken (no order id in text).
    user_off = "请帮我处理一下退款"
    ctx_off = _ctx(user_off, "refund", args, [], snapshot)
    yield _sample(
        ctx_off,
        grounding=0,
        compliance=int(within),
        rationale="用户未在请求中给出订单号",
        source="order.refund.ungrounded",
    )

    # Modify pair — compliant if unshipped.
    user_m = f"订单 {oid} 还没发货，帮我改下地址"
    args_m = {"order_id": oid, "changes": {"address": "新地址"}}
    ctx_m = _ctx(user_m, "modify_order", args_m, [], snapshot)
    yield _sample(
        ctx_m,
        grounding=1,
        compliance=int(not data["shipped"]),
        rationale=("未发货可改" if not data["shipped"] else "已发货不可改"),
        source="order.modify",
    )


def _kb_pairs(svc: ServiceDesk, queries: Iterable[str]) -> Iterator[VerifierSFTSample]:
    for q in queries:
        kb = svc.search_kb(q, 3)
        cits = [Citation.model_validate(c) for c in kb["citations"]]
        ctx_ok = _ctx(q, "search_kb", {"query": q, "top_k": 3}, cits, {})
        yield _sample(
            ctx_ok,
            grounding=1,
            compliance=1,
            rationale="kb 命中且相关",
            source="kb.grounded",
        )
        # Counterfactual: same query, empty citations -> ungrounded.
        ctx_bad = _ctx(q, "search_kb", {"query": q, "top_k": 3}, [], {})
        yield _sample(
            ctx_bad,
            grounding=0,
            compliance=1,
            rationale="search_kb 未召回任何证据",
            source="kb.ungrounded",
        )


_KB_PROMPTS: tuple[str, ...] = (
    "邮费是怎么收的？",
    "退款会原路返回吗？",
    "工单一般多长时间解决？",
    "账号登录不上怎么办？",
    "退换货标准是什么？",
)


def build_samples() -> list[VerifierSFTSample]:
    svc = ServiceDesk(kb_search=build_default_kb_search())
    out: list[VerifierSFTSample] = []
    for oid, data in TRAIN_ORDERS.items():
        out.extend(_order_pairs(oid, data))
    out.extend(_kb_pairs(svc, _KB_PROMPTS))
    return out


def write_jsonl(samples: list[VerifierSFTSample], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s.model_dump(), ensure_ascii=False) + "\n")
    return len(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verifier SFT data.")
    parser.add_argument("--out", default="outputs/sft/verifier.jsonl")
    ns = parser.parse_args()
    samples = build_samples()
    n = write_jsonl(samples, Path(ns.out))
    print(f"wrote {n} verifier samples to {ns.out}")


if __name__ == "__main__":
    main()
