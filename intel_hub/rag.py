"""RAG 知识库问答：正文分块索引 + 混合检索（向量×关键词）+ 带引用的 LLM 回答。

混合检索：向量语义一路 + SQLite FTS5(trigram) 关键词一路，RRF 融合。
语义路管"意思相近"，关键词路管"专有名词/产品名精确命中"，互补盲区。
规模说明：块量级在十万以下时 numpy 暴力余弦是精确解且零运维，
更大规模可平替 ChromaDB/pgvector（检索已收敛在 retrieve() 一处）。
"""
from __future__ import annotations

import sqlite3

import numpy as np

from . import llm
from .content import chunk_text
from .db import (
    fts_search,
    get_chunks_by_ids,
    get_items_without_chunks,
    get_unvectorized_chunks,
    load_chunk_embeddings,
    replace_chunks,
    set_chunk_vector,
)

MODEL_NAME = "intfloat/multilingual-e5-large"  # 多语言检索强模型
_model = None

# E5 官方用法要求查询/文档分别加前缀；fastembed 对该模型的 query_embed
# 实测不加前缀（与 embed 输出完全一致），所以这里手动加。
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


def _get_model():
    """模型单例懒加载（首次会下载，约 2GB）。"""
    global _model
    if _model is None:
        from fastembed import TextEmbedding

        _model = TextEmbedding(model_name=MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """文档侧向量化（加 passage: 前缀）。"""
    return np.array(
        list(_get_model().embed([PASSAGE_PREFIX + t for t in texts])), dtype=np.float32
    )


def embed_query(text: str) -> np.ndarray:
    """查询侧向量化（加 query: 前缀，E5 检索的官方要求，实测能拉开区分度）。"""
    return np.array(list(_get_model().embed([QUERY_PREFIX + text])), dtype=np.float32)[0]


# ---------- 索引 ----------

def index_pending_items(conn: sqlite3.Connection, limit: int = 200) -> int:
    """给还没有分块的条目建立块索引。正文存在就按正文分块，否则用 标题+摘要 单块。"""
    rows = get_items_without_chunks(conn, limit)
    for row in rows:
        if row["content"]:
            base = f"{row['title']}\n{row['content']}"
            texts = chunk_text(base)
        else:
            texts = [f"{row['title']}\n{row['summary']}"]
        replace_chunks(conn, row["id"], texts, title=row["title"])
    return len(rows)


def embed_pending_items(conn: sqlite3.Connection, limit: int = 500) -> int:
    """给所有还没向量的块计算 embedding，返回处理块数。"""
    rows = get_unvectorized_chunks(conn, limit)
    if not rows:
        return 0
    # 每块都拼上标题再向量化：否则标题信号只存在于第一块，检索时被稀释
    vectors = embed_texts([f"{row['title']}\n{row['text']}" for row in rows])
    for row, vec in zip(rows, vectors):
        set_chunk_vector(conn, row["id"], vec.astype(np.float32).tobytes())
    return len(rows)


# ---------- 检索 ----------

def _vector_rank(conn: sqlite3.Connection, question: str, limit: int = 10) -> tuple[list[int], dict[int, float]]:
    """向量路：返回 (按相似度排序的 chunk_id 列表, {chunk_id: 相似度})。"""
    rows = load_chunk_embeddings(conn)
    if not rows:
        return [], {}
    q = embed_query(question)
    mat = np.array([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
    q_norm = q / (np.linalg.norm(q) + 1e-9)
    m_norm = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)
    sims = m_norm @ q_norm
    top = sims.argsort()[::-1][:limit]
    ids = [rows[i]["chunk_id"] for i in top]
    sim_map = {rows[i]["chunk_id"]: float(sims[i]) for i in top}
    return ids, sim_map


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion：多路排名按 1/(k+名次) 累加融合，降序输出。"""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def retrieve(
    conn: sqlite3.Connection, question: str, top_k: int = 5
) -> list[tuple[sqlite3.Row, float]]:
    """混合检索：向量路 + FTS 关键词路 RRF 融合；每个条目只保留排名最高的块。

    返回 [(含 chunk_text 与条目信息的 row, 向量相似度)]，按融合名次降序。
    """
    vec_ids, sim_map = _vector_rank(conn, question)
    fts_ids = [cid for cid, _ in fts_search(conn, question)]
    fused = rrf_fuse([vec_ids, fts_ids])
    if not fused:
        return []

    row_by_id = get_chunks_by_ids(conn, [cid for cid, _ in fused])
    seen_items, out = set(), []
    for chunk_id, _ in fused:
        row = row_by_id.get(chunk_id)
        if row is None or row["item_id"] in seen_items:
            continue
        seen_items.add(row["item_id"])
        out.append((row, sim_map.get(chunk_id, 0.0)))
        if len(out) >= top_k:
            break
    return out


# ---------- 问答 ----------

REWRITE_PROMPT = """你是检索查询改写器。把用户问题改写成适合搜索引擎的查询：
提取核心关键词（专有名词保留原文，中英文都可保留），去掉口语化表达。
输出 JSON：{{"query": "改写后的查询"}}。问题：{question}"""


def rewrite_query(question: str) -> str:
    """查询改写，失败时降级为原问题（绝不让改写拖垮问答）。"""
    try:
        result = llm.chat_json(REWRITE_PROMPT.format(question=question), question)
        return result.get("query") or question
    except Exception:
        return question


ANSWER_PROMPT = """你是知识库问答助手。请根据给定资料回答用户问题。要求：
1. 只依据资料内容回答，资料不足就明说"知识库中没有足够信息"
2. 回答中用脚注引用来源编号，如 [1][3]
3. 输出 JSON：{{"answer": "回答正文", "cited": [引用到的编号]}}

用户问题：{question}"""


def build_context(hits: list[tuple[sqlite3.Row, float]]) -> tuple[str, list[dict]]:
    """把检索结果拼成编号资料列表，返回 (prompt 用的文本, 来源列表)。"""
    lines, sources = [], []
    for i, (row, sim) in enumerate(hits, 1):
        time = (row["published_at"] or row["fetched_at"] or "")[:10]
        lines.append(f"[{i}] {row['title']}（{row['source']}，{time}）")
        if row["chunk_text"]:
            lines.append(f"    内容：{row['chunk_text']}")
        sources.append({
            "index": i,
            "title": row["title"],
            "source": row["source"],
            "url": row["url"],
            "similarity": round(sim, 3),
            "match_type": "vector" if sim > 0 else "keyword",  # keyword=FTS 关键词路命中
        })
    return "\n".join(lines), sources


def ask(
    conn: sqlite3.Connection, question: str, top_k: int = 5
) -> tuple[str, list[dict]]:
    """完整问答：查询改写 -> 混合检索 -> 组装上下文 -> LLM 生成带引用的回答。"""
    search_query = rewrite_query(question)
    hits = retrieve(conn, search_query, top_k)
    if not hits:
        return "知识库还是空的，先运行 embed 建立索引。", []

    context, sources = build_context(hits)
    result = llm.chat_json(ANSWER_PROMPT.format(question=question), context)
    cited = result.get("cited", [])
    cited_sources = [s for s in sources if s["index"] in cited]
    return result.get("answer", ""), cited_sources
