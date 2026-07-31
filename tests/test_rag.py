"""RAG 检索与问答组装测试（不下载模型、不调真实 API）。"""
import numpy as np

from intel_hub import rag
from intel_hub.db import (
    connect,
    get_chunks_by_ids,
    insert_entries,
    replace_chunks,
    set_chunk_vector,
)
from intel_hub.fetcher import Entry


def _entry(url: str, title: str, summary: str) -> Entry:
    return Entry(source="源", title=title, url=url,
                 author=None, published_at=None, summary=summary)


def _seed_db():
    conn = connect(":memory:")
    insert_entries(conn, [
        _entry("https://a.com/1", "苹果发布新手机", "苹果手机摘要"),
        _entry("https://b.com/2", "谷歌升级大模型", "谷歌模型摘要"),
    ])
    ids1 = replace_chunks(conn, 1, ["苹果手机全新发布，搭载新芯片"])
    ids2 = replace_chunks(conn, 2, ["谷歌大模型升级，性能翻倍"])
    for cid, vec in [(ids1[0], [1.0, 0.0, 0.0]), (ids2[0], [0.0, 1.0, 0.0])]:
        set_chunk_vector(conn, cid, np.array(vec, dtype=np.float32).tobytes())
    return conn


def test_retrieve_ranks_by_similarity(monkeypatch):
    monkeypatch.setattr(
        rag, "embed_query",
        lambda t: np.array([1.0, 0.0, 0.0] if "苹果" in t else [0.0, 0.0, 1.0],
                           dtype=np.float32),
    )
    conn = _seed_db()

    hits = rag.retrieve(conn, "苹果有什么新闻", top_k=2)
    assert hits[0][0]["title"] == "苹果发布新手机"
    assert hits[0][1] > hits[1][1]


def test_build_context_numbers_sources():
    conn = _seed_db()
    row_by_id = get_chunks_by_ids(conn, [1, 2])
    hits = [(row_by_id[1], 0.9), (row_by_id[2], 0.5)]
    context, sources = rag.build_context(hits)

    assert "[1] 苹果发布新手机" in context
    assert "[2] 谷歌升级大模型" in context
    assert "苹果手机全新发布" in context  # 正文块进入上下文
    assert sources[0]["url"] == "https://a.com/1"
    assert sources[1]["similarity"] == 0.5
