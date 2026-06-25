"""Tests for the multimodal worker mock + ColPali-style visual index mock."""

from __future__ import annotations

from agent.multimodal import MockVLWorker, VisualObservation, get_vl_worker
from rag.visual import ColPaliMockIndex, build_index


def test_mock_worker_proposes_query_when_order_id_visible() -> None:
    worker = MockVLWorker()
    pages = [VisualObservation(doc_id="screen1", summary="订单号 A1001 等待发货", width=800, height=600)]
    action = worker.propose("看一下这张截图", pages)
    assert action.tool.name == "query_order"
    assert action.tool.arguments["order_id"] == "A1001"
    assert action.region != (0, 0, 0, 0)


def test_mock_worker_falls_back_to_kb_search() -> None:
    worker = MockVLWorker()
    pages = [VisualObservation(doc_id="screen1", summary="包邮门槛说明")]
    action = worker.propose("这张截图说啥", pages)
    assert action.tool.name == "search_kb"


def test_get_vl_worker_defaults_to_mock() -> None:
    worker = get_vl_worker()
    assert worker.name in {"mock-vl", "qwen-vl"}


def test_visual_index_ranks_relevant_pages_higher() -> None:
    pages = [
        VisualObservation(doc_id="a", summary="包邮门槛 99 元"),
        VisualObservation(doc_id="b", summary="登录密码忘记如何重置"),
        VisualObservation(doc_id="c", summary="工单处理 SLA 时效"),
    ]
    idx = build_index(pages)
    hits = idx.search("包邮 多少 钱", top_k=3)
    assert hits[0].observation.doc_id == "a"
    assert all(0.0 <= h.score <= 1.0 for h in hits)


def test_visual_index_empty_returns_empty() -> None:
    idx = ColPaliMockIndex()
    assert idx.search("anything", top_k=3) == []
