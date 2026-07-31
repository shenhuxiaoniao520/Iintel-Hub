"""抓取流水线：信息源 -> 解析 -> 去重 -> 打分 -> 向量索引 全链路。"""
from __future__ import annotations

import sqlite3

from .config import Config
from .db import insert_entries
from .dedup import dedup_recent
from .enrich import enrich_pending
from .fetcher import fetch_source
from .rag import embed_pending_items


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


def run_full(config: Config, conn: sqlite3.Connection) -> dict[str, int | str]:
    """完整一轮：抓取 → 去重 → LLM 打分 → 向量索引。调度器和 Web 一键运行共用。"""
    stats = run_fetch(config, conn)
    stats["_scored"] = enrich_pending(config, conn)
    stats["_embedded"] = embed_pending_items(conn)
    return stats
