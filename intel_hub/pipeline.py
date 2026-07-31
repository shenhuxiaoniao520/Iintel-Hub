"""抓取流水线：信息源 -> 解析 -> 去重 -> 打分 -> 正文 -> 分块 -> 向量索引。"""
from __future__ import annotations

import sqlite3
import time

from .config import Config
from .content import fetch_article_text
from .db import get_items_without_content, insert_entries, set_item_content
from .dedup import dedup_recent
from .enrich import enrich_pending
from .fetcher import fetch_source
from .rag import embed_pending_items, index_pending_items


def run_fetch(config: Config, conn: sqlite3.Connection) -> dict[str, int | str]:
    """对所有配置的信息源执行一次抓取，返回各源统计（_duplicates 为去重条数）。"""
    stats: dict[str, int | str] = {}
    for source in config.sources:
        try:
            entries = fetch_source(source.name, source.url)
            new_count = insert_entries(conn, entries)
            stats[source.name] = new_count
        except Exception as exc:  # 单个源失败不拖垮整轮抓取
            stats[source.name] = f"失败: {exc}"
    stats["_duplicates"] = dedup_recent(conn)
    return stats


def fetch_contents(conn: sqlite3.Connection, limit: int = 30, delay: float = 0.3) -> int:
    """给没有正文的条目抓正文（高分优先，串行带间隔）。返回成功条数。"""
    rows = get_items_without_content(conn, limit)
    done = 0
    for row in rows:
        text = fetch_article_text(row["url"])
        if text:
            set_item_content(conn, row["id"], text)
            done += 1
        time.sleep(delay)  # 礼貌间隔，频率等同正常浏览
    return done


def run_full(config: Config, conn: sqlite3.Connection) -> dict[str, int | str]:
    """完整一轮：抓取 → 去重 → LLM 打分 → 正文 → 分块 → 向量索引。"""
    stats = run_fetch(config, conn)
    stats["_scored"] = enrich_pending(config, conn)
    stats["_content"] = fetch_contents(conn)
    stats["_chunked"] = index_pending_items(conn)
    stats["_embedded"] = embed_pending_items(conn)
    return stats
