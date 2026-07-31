"""每日导读：把筛选后的资讯交给 LLM 写成一份简报。"""
from __future__ import annotations

import sqlite3

from . import llm
from .db import query_items

DIGEST_PROMPT = """你是情报编辑。根据以下资讯写一份导读。要求：
1. overview：2-3 句总览，概括这批资讯里最值得关注的趋势和话题
2. picks：挑 3-5 条最重要的，各写一句中文点评（说清为什么值得关注）
3. 输出 JSON：{{"overview": "...", "picks": [{{"index": 序号, "comment": "..."}}]}}"""


def build_digest(
    conn: sqlite3.Connection,
    hours: int | None = None,
    source: str | None = None,
    min_score: float = 7.0,
    keyword: str | None = None,
    category: str | None = None,
    limit: int = 20,
) -> dict:
    """按用户筛选条件生成导读，返回 {"overview": str, "items": [带 comment 的条目]}。"""
    rows = query_items(
        conn, hours=hours, source=source, min_score=min_score,
        search=keyword or None, category=category, limit=limit,
    )
    if not rows:
        return {"overview": "该筛选条件下没有匹配的情报，放宽条件或先运行一轮抓取。", "items": []}

    lines = []
    for i, row in enumerate(rows, 1):
        lines.append(f"{i}. [★{row['score']}] {row['title']}（{row['source']}）")
        if row["summary_ai"]:
            lines.append(f"   摘要：{row['summary_ai']}")

    result = llm.chat_json(DIGEST_PROMPT, "\n".join(lines))
    comments = {int(p["index"]): p["comment"] for p in result.get("picks", [])}

    items = []
    for i, row in enumerate(rows, 1):
        items.append({
            "source": row["source"],
            "title": row["title"],
            "url": row["url"],
            "time": (row["published_at"] or row["fetched_at"] or "")[:16],
            "score": row["score"],
            "summary": row["summary_ai"],
            "comment": comments.get(i),
        })
    return {"overview": result.get("overview", ""), "items": items}
