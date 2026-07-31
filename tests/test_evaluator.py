"""评估指标计算测试（不碰真实模型与 API）。"""
import numpy as np

from intel_hub import rag
from intel_hub.db import connect, insert_entries
from intel_hub.evaluator import eval_retrieval, eval_scoring
from intel_hub.fetcher import Entry


def _entry(url: str, title: str) -> Entry:
    return Entry(source="源", title=title, url=url,
                 author=None, published_at=None, summary=None)


def test_eval_retrieval_counts_hits(monkeypatch):
    conn = connect(":memory:")
    fake_hits = [
        ({"url": "https://a.com/target"}, 0.9),
        ({"url": "https://b.com/other"}, 0.5),
    ]
    monkeypatch.setattr(rag, "retrieve", lambda conn, q, top_k: fake_hits)

    cases = [
        {"question": "能命中的", "expect_url_contains": "target"},
        {"question": "命不中的", "expect_url_contains": "missing"},
    ]
    result = eval_retrieval(conn, cases)
    assert result["hits"] == 1
    assert result["hit_rate"] == 0.5
    assert result["cases"][0]["hit"] is True
    assert result["cases"][1]["hit"] is False


def test_eval_scoring_confusion_matrix():
    conn = connect(":memory:")
    insert_entries(conn, [
        _entry("https://a.com/tp", "高分且相关"),
        _entry("https://a.com/fp", "高分但不相关"),
        _entry("https://a.com/tn", "低分且不相关"),
        _entry("https://a.com/fn", "低分但相关"),
    ])
    conn.execute("UPDATE items SET score=9 WHERE url='https://a.com/tp'")
    conn.execute("UPDATE items SET score=8 WHERE url='https://a.com/fp'")
    conn.execute("UPDATE items SET score=2 WHERE url='https://a.com/tn'")
    conn.execute("UPDATE items SET score=3 WHERE url='https://a.com/fn'")
    conn.commit()

    cases = [
        {"expect_url_contains": "tp", "relevant": True},
        {"expect_url_contains": "fp", "relevant": False},
        {"expect_url_contains": "tn", "relevant": False},
        {"expect_url_contains": "fn", "relevant": True},
    ]
    result = eval_scoring(conn, cases, threshold=7.0)
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (1, 1, 1, 1)
    assert result["agreement"] == 0.5
    assert len(result["disagreements"]) == 2
