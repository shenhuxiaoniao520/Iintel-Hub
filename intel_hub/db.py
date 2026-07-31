"""SQLite 存储层。"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from .fetcher import Entry

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL UNIQUE,
    author TEXT,
    published_at TEXT,
    summary_raw TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    status TEXT NOT NULL DEFAULT 'new',
    score REAL,
    summary_ai TEXT,
    duplicate_of INTEGER
);
CREATE INDEX IF NOT EXISTS idx_items_published ON items(published_at);
CREATE INDEX IF NOT EXISTS idx_items_status ON items(status);

CREATE TABLE IF NOT EXISTS embeddings (
    item_id INTEGER PRIMARY KEY,
    vector BLOB NOT NULL,
    model TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _ensure_columns(conn)
    return conn


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """轻量迁移：老版本的库缺列时补列（CREATE TABLE IF NOT EXISTS 不会更新已有表）。"""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(items)")}
    if "duplicate_of" not in cols:
        conn.execute("ALTER TABLE items ADD COLUMN duplicate_of INTEGER")
        conn.commit()


def insert_entries(conn: sqlite3.Connection, entries: Iterable["Entry"]) -> int:
    """按 URL 去重插入，返回实际新增的条数。"""
    before = conn.total_changes
    conn.executemany(
        """
        INSERT OR IGNORE INTO items (source, title, url, author, published_at, summary_raw)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (e.source, e.title, e.url, e.author, e.published_at, e.summary)
            for e in entries
        ],
    )
    conn.commit()
    return conn.total_changes - before


def list_items(
    conn: sqlite3.Connection,
    limit: int = 20,
    order_by_score: bool = False,
    search: str | None = None,
) -> list[sqlite3.Row]:
    order = "score DESC" if order_by_score else "COALESCE(published_at, fetched_at) DESC"
    where = "status != 'duplicate'"
    params: list = []
    if search:
        where += " AND (title LIKE ? OR summary_ai LIKE ?)"
        params += [f"%{search}%", f"%{search}%"]
    params.append(limit)
    return conn.execute(
        f"""
        SELECT source, title, url, published_at, fetched_at, status, score, summary_ai
        FROM items
        WHERE {where}
        ORDER BY {order}
        LIMIT ?
        """,
        params,
    ).fetchall()


def query_items(
    conn: sqlite3.Connection,
    hours: int | None = None,
    source: str | None = None,
    min_score: float = 0.0,
    search: str | None = None,
    limit: int = 20,
) -> list[sqlite3.Row]:
    """按条件筛选已打分条目（供每日导读使用）。"""
    where = "status = 'scored' AND score >= ?"
    params: list = [min_score]
    if hours:
        where += " AND fetched_at >= datetime('now', ?)"
        params.append(f"-{hours} hours")
    if source:
        where += " AND source = ?"
        params.append(source)
    if search:
        where += " AND (title LIKE ? OR summary_ai LIKE ?)"
        params += [f"%{search}%", f"%{search}%"]
    params.append(limit)
    return conn.execute(
        f"""
        SELECT source, title, url, published_at, fetched_at, score, summary_ai
        FROM items
        WHERE {where}
        ORDER BY score DESC, id DESC
        LIMIT ?
        """,
        params,
    ).fetchall()


def list_sources(conn: sqlite3.Connection) -> list[str]:
    """库内出现过的全部信息源（供筛选下拉框）。"""
    return [
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT source FROM items ORDER BY source"
        ).fetchall()
    ]


def count_items(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]


def count_recent(conn: sqlite3.Connection, hours: int = 24) -> int:
    """近 N 小时入库的条数。"""
    return conn.execute(
        "SELECT COUNT(*) FROM items WHERE fetched_at >= datetime('now', ?)",
        (f"-{hours} hours",),
    ).fetchone()[0]


def count_high_score(conn: sqlite3.Connection, threshold: float = 8.0) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM items WHERE score >= ?", (threshold,)
    ).fetchone()[0]


def count_sources(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(DISTINCT source) FROM items").fetchone()[0]


def get_items_for_embedding(conn: sqlite3.Connection, limit: int = 500) -> list[sqlite3.Row]:
    """还没有向量的非重复条目（优先用 AI 摘要，没有就用原始摘要）。"""
    return conn.execute(
        """
        SELECT i.id, i.title, COALESCE(i.summary_ai, i.summary_raw, '') AS text
        FROM items i
        LEFT JOIN embeddings e ON e.item_id = i.id
        WHERE i.status != 'duplicate' AND e.item_id IS NULL
        ORDER BY i.id
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def upsert_embedding(conn: sqlite3.Connection, item_id: int, vector: bytes, model: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO embeddings (item_id, vector, model) VALUES (?, ?, ?)",
        (item_id, vector, model),
    )
    conn.commit()


def load_embeddings(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """加载全部向量及其条目信息，用于内存内余弦检索。"""
    return conn.execute(
        """
        SELECT e.item_id, e.vector, i.source, i.title, i.url,
               i.published_at, i.fetched_at,
               COALESCE(i.summary_ai, i.summary_raw, '') AS text
        FROM embeddings e
        JOIN items i ON i.id = e.item_id
        WHERE i.status != 'duplicate'
        """
    ).fetchall()


def count_embeddings(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
