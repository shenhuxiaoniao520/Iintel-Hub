"""RAG 检索与问答组装测试（不下载模型、不调真实 API）。"""
import numpy as np

from intel_hub import rag
from intel_hub.db import connect, insert_entries, upsert_embedding
from intel_hub.fetcher import Entry


def _entry(url: str, title: str, summary: str) -> Entry:
    return Entry(source="源", title=title, url=url,
                 author=None, published_at=None, summary=summary)


def _fake_embed(texts: list[str]) -> np.ndarray:
    """测试用假向量：按文本内容映射到固定方向。"""
    vecs = []
    for t in texts:
        if "苹果" in t:
            vecs.append([1.0, 0.0, 0.0])
        elif "谷歌" in t:
            vecs.append([0.0, 1.0, 0.0])
        else:
            vecs.append([0.0, 0.0, 1.0])
    return np.array(vecs, dtype=np.float32)


def _seed_db() -> object:
    conn = connect(":memory:")
    insert_entries(conn, [
        _entry("https://a.com/1", "苹果发布新手机", "苹果手机摘要"),
        _entry("https://b.com/2", "谷歌升级大模型", "谷歌模型摘要"),
    ])
    for item_id, vec in [(1, [1.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0])]:
        upsert_embedding(conn, item_id,
                         np.array(vec, dtype=np.float32).tobytes(), "test")
    return conn


def test_retrieve_ranks_by_similarity(monkeypatch):
    monkeypatch.setattr(rag, "embed_texts", _fake_embed)
    monkeypatch.setattr(rag, "embed_query", lambda t: _fake_embed([t])[0])
    conn = _seed_db()

    hits = rag.retrieve(conn, "苹果有什么新闻", top_k=2)
    assert hits[0][0]["title"] == "苹果发布新手机"
    assert hits[0][1] > hits[1][1]


def test_build_context_numbers_sources():
    conn = _seed_db()
    rows = conn.execute(
        "SELECT e.item_id, e.vector, i.source, i.title, i.url,"
        "       i.published_at, i.fetched_at,"
        "       COALESCE(i.summary_ai, i.summary_raw, '') AS text"
        "    FROM embeddings e JOIN items i ON i.id = e.item_id"
    ).fetchall()
    hits = [(rows[0], 0.9), (rows[1], 0.5)]
    context, sources = rag.build_context(hits)

    assert "[1] 苹果发布新手机" in context
    assert "[2] 谷歌升级大模型" in context
    assert sources[0]["url"] == "https://a.com/1"
    assert sources[1]["similarity"] == 0.5
