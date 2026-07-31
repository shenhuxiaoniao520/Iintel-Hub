"""RAG 知识库问答：本地 embedding + 余弦检索 + 带引用的 LLM 回答。

规模说明：条目量级在万级以下时，numpy 暴力余弦是精确解且零运维，
不需要引入向量数据库；规模上去后可平滑替换为 ChromaDB/pgvector。
"""
from __future__ import annotations

import sqlite3

import numpy as np

from . import llm
from .db import get_items_for_embedding, load_embeddings, upsert_embedding

MODEL_NAME = "intfloat/multilingual-e5-large"  # 多语言检索强模型；small-zh 区分度不足、bge-m3 fastembed 不支持，故选此
_model = None


def _get_model():
    """模型单例懒加载（首次会下载，约 100MB）。"""
    global _model
    if _model is None:
        from fastembed import TextEmbedding

        _model = TextEmbedding(model_name=MODEL_NAME)
    return _model


# E5 官方用法要求查询/文档分别加前缀；fastembed 对该模型的 query_embed
# 实测不加前缀（与 embed 输出完全一致），所以这里手动加。
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


def embed_texts(texts: list[str]) -> np.ndarray:
    """文档侧向量化（加 passage: 前缀）。"""
    return np.array(
        list(_get_model().embed([PASSAGE_PREFIX + t for t in texts])), dtype=np.float32
    )


def embed_query(text: str) -> np.ndarray:
    """查询侧向量化（加 query: 前缀，E5 检索的官方要求，实测能拉开区分度）。"""
    return np.array(list(_get_model().embed([QUERY_PREFIX + text])), dtype=np.float32)[0]


def embed_pending_items(conn: sqlite3.Connection, limit: int = 500) -> int:
    """给所有还没向量的条目计算 embedding，返回处理条数。"""
    rows = get_items_for_embedding(conn, limit)
    if not rows:
        return 0
    texts = [f"{row['title']}\n{row['text']}" for row in rows]
    vectors = embed_texts(texts)
    for row, vec in zip(rows, vectors):
        upsert_embedding(conn, row["id"], vec.astype(np.float32).tobytes(), MODEL_NAME)
    return len(rows)


def retrieve(
    conn: sqlite3.Connection, question: str, top_k: int = 5
) -> list[tuple[sqlite3.Row, float]]:
    """余弦相似度检索，返回 (条目, 相似度) 列表，按相似度降序。"""
    rows = load_embeddings(conn)
    if not rows:
        return []
    q = embed_query(question)
    mat = np.array([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
    q_norm = q / (np.linalg.norm(q) + 1e-9)
    m_norm = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)
    sims = m_norm @ q_norm
    top = sims.argsort()[::-1][:top_k]
    return [(rows[i], float(sims[i])) for i in top]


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
        if row["text"]:
            lines.append(f"    摘要：{row['text']}")
        sources.append({
            "index": i,
            "title": row["title"],
            "source": row["source"],
            "url": row["url"],
            "similarity": round(sim, 3),
        })
    return "\n".join(lines), sources


def ask(
    conn: sqlite3.Connection, question: str, top_k: int = 5
) -> tuple[str, list[dict]]:
    """完整问答：检索 -> 组装上下文 -> LLM 生成带引用的回答。"""
    hits = retrieve(conn, question, top_k)
    if not hits:
        return "知识库还是空的，先运行 embed 建立索引。", []

    context, sources = build_context(hits)
    result = llm.chat_json(ANSWER_PROMPT.format(question=question), context)
    cited = result.get("cited", [])
    cited_sources = [s for s in sources if s["index"] in cited]
    return result.get("answer", ""), cited_sources
