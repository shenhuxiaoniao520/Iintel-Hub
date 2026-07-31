"""正文分块 / RRF 融合 / FTS 关键词检索测试。"""
from intel_hub.content import chunk_text
from intel_hub.db import connect, fts_search, insert_entries, replace_chunks
from intel_hub.fetcher import Entry
from intel_hub.rag import rrf_fuse


def test_chunk_short_text_single_chunk():
    assert chunk_text("第一段。\n第二段。", max_chars=500) == ["第一段。\n第二段。"]


def test_chunk_long_text_respects_max_chars():
    text = "很长的一段。" * 200  # 约 1200 字，无换行的超长段落
    chunks = chunk_text(text, max_chars=500, overlap=50)
    assert len(chunks) >= 2
    assert all(len(c) <= 500 for c in chunks)


def test_chunk_packs_paragraphs():
    text = "\n".join(f"第{i}段内容。" for i in range(50))
    chunks = chunk_text(text, max_chars=100, overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_rrf_prefers_item_in_both_rankings():
    vec = [1, 2, 3]
    fts = [2, 9]
    fused = rrf_fuse([vec, fts])
    # 块 2 同时出现在两路，融合后应排第一
    assert fused[0][0] == 2


def test_fts_chinese_substring_match():
    conn = connect(":memory:")
    insert_entries(conn, [
        Entry(source="源", title="t", url="https://a.com/1",
              author=None, published_at=None, summary=None),
    ])
    replace_chunks(conn, 1, ["DeepSeek 发布了新模型，推理能力大幅提升"])

    hits = fts_search(conn, "新模型 推理")
    assert len(hits) == 1
    # 2 字词不满足 trigram 最小长度，应返回空（向量路兜底）
    assert fts_search(conn, "模型") == []
