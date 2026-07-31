"""标题相似度去重：同一新闻被多个源报道时只保留一条。

用归一化标题的字符 bigram Jaccard 相似度，本地计算、零 API 成本、
结果确定可测试。后续信息源增多时可平滑替换为 embedding 方案。
"""
from __future__ import annotations

import re
import sqlite3

DEFAULT_THRESHOLD = 0.65


def normalize_title(title: str) -> str:
    """小写化并去掉所有标点与空白，只留文字和数字。"""
    return re.sub(r"[^\w]+", "", title.lower())


def _bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def similarity(a: str, b: str) -> float:
    """两个标题的 Jaccard 相似度，0~1。"""
    ga, gb = _bigrams(normalize_title(a)), _bigrams(normalize_title(b))
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def find_duplicate(
    title: str, candidates: list[tuple[int, str]], threshold: float = DEFAULT_THRESHOLD
) -> int | None:
    """在候选 (id, 标题) 中找最相似的一条，超过阈值则返回其 id。"""
    best_id, best_score = None, 0.0
    for cid, ctitle in candidates:
        score = similarity(title, ctitle)
        if score > best_score:
            best_id, best_score = cid, score
    return best_id if best_score >= threshold else None


def dedup_recent(
    conn: sqlite3.Connection,
    threshold: float = DEFAULT_THRESHOLD,
    window: int = 300,
) -> int:
    """把 status='new' 的条目与近期条目比对，相似的标记为 duplicate 并指向保留条。

    返回本轮标记的重复条数。被标记的条目不会进入后续 LLM 打分，节省 token。
    """
    candidates = [
        (row["id"], row["title"])
        for row in conn.execute(
            "SELECT id, title FROM items WHERE status != 'duplicate' "
            "ORDER BY id DESC LIMIT ?",
            (window,),
        ).fetchall()
    ]
    new_rows = conn.execute(
        "SELECT id, title FROM items WHERE status = 'new' ORDER BY id"
    ).fetchall()

    count = 0
    for row in new_rows:
        others = [(cid, t) for cid, t in candidates if cid != row["id"]]
        dup_of = find_duplicate(row["title"], others, threshold)
        if dup_of is not None:
            conn.execute(
                "UPDATE items SET status = 'duplicate', duplicate_of = ? WHERE id = ?",
                (dup_of, row["id"]),
            )
            count += 1
        else:
            candidates.append((row["id"], row["title"]))  # 同批新条目之间也要互查
    conn.commit()
    return count
