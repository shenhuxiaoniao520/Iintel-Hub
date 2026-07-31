"""SQLite 存储层：条目 + 正文分块（chunks）+ FTS5 关键词索引（trigram）。"""
from __future__ import annotations

import re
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
    content TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    status TEXT NOT NULL DEFAULT 'new',
    score REAL,
    summary_ai TEXT,
    duplicate_of INTEGER
);
CREATE INDEX IF NOT EXISTS idx_items_published ON items(published_at);
CREATE INDEX IF NOT EXISTS idx_items_status ON items(status);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    text TEXT NOT NULL,
    vector BLOB,
    UNIQUE(item_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_chunks_item ON chunks(item_id);

-- trigram 分词支持中文子串匹配（≥3 字），用于混合检索的关键词一路
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize='trigram');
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
    for column, ddl in [("duplicate_of", "INTEGER"), ("content", "TEXT"), ("category", "TEXT")]:
        if column not in cols:
            conn.execute(f"ALTER TABLE items ADD COLUMN {column} {ddl}")
    conn.commit()


# ---------- 条目 ----------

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
    offset: int = 0,
    order_by_score: bool = False,
    search: str | None = None,
    category: str | None = None,
) -> list[sqlite3.Row]:
    order = "score DESC" if order_by_score else "COALESCE(published_at, fetched_at) DESC"
    where, params = _feed_filters(search, category)
    params += [limit, offset]
    return conn.execute(
        f"""
        SELECT source, title, url, published_at, fetched_at, status, score, summary_ai, category
        FROM items
        WHERE {where}
        ORDER BY {order}
        LIMIT ? OFFSET ?
        """,
        params,
    ).fetchall()


def count_feed_items(
    conn: sqlite3.Connection, search: str | None = None, category: str | None = None
) -> int:
    """与 list_items 同条件的总数（翻页用）。"""
    where, params = _feed_filters(search, category)
    return conn.execute(f"SELECT COUNT(*) FROM items WHERE {where}", params).fetchone()[0]


def _feed_filters(search: str | None, category: str | None) -> tuple[str, list]:
    where = "status != 'duplicate'"
    params: list = []
    if search:
        where += " AND (title LIKE ? OR summary_ai LIKE ?)"
        params += [f"%{search}%", f"%{search}%"]
    if category:
        where += " AND category = ?"
        params.append(category)
    return where, params


def list_categories(conn: sqlite3.Connection) -> list[str]:
    """库内已出现的领域（供筛选下拉框）。"""
    return [
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT category FROM items WHERE category IS NOT NULL ORDER BY category"
        ).fetchall()
    ]


def query_items(
    conn: sqlite3.Connection,
    hours: int | None = None,
    source: str | None = None,
    min_score: float = 0.0,
    search: str | None = None,
    category: str | None = None,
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
    if category:
        where += " AND category = ?"
        params.append(category)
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


# ---------- 正文 ----------

def get_items_without_content(conn: sqlite3.Connection, limit: int = 30) -> list[sqlite3.Row]:
    """还没抓过正文的非重复条目（高分优先，正文投入先给重要内容）。"""
    return conn.execute(
        """
        SELECT id, url, score FROM items
        WHERE status != 'duplicate' AND content IS NULL
        ORDER BY COALESCE(score, 0) DESC, id
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def set_item_content(conn: sqlite3.Connection, item_id: int, content: str) -> None:
    conn.execute("UPDATE items SET content = ? WHERE id = ?", (content, item_id))
    conn.commit()


# ---------- 分块与索引 ----------

def replace_chunks(
    conn: sqlite3.Connection, item_id: int, texts: list[str], title: str = ""
) -> list[int]:
    """重建某条目的全部块（先删后插），并同步 FTS 索引（FTS 文本带标题）。返回块 id 列表。"""
    old_ids = [
        row[0]
        for row in conn.execute("SELECT id FROM chunks WHERE item_id = ?", (item_id,)).fetchall()
    ]
    if old_ids:
        conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in old_ids])
        conn.execute("DELETE FROM chunks WHERE item_id = ?", (item_id,))

    ids = []
    for seq, text in enumerate(texts):
        cur = conn.execute(
            "INSERT INTO chunks (item_id, seq, text) VALUES (?, ?, ?)",
            (item_id, seq, text),
        )
        chunk_id = cur.lastrowid
        fts_text = f"{title}\n{text}" if title else text
        conn.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (chunk_id, fts_text))
        ids.append(chunk_id)
    conn.commit()
    return ids


def get_items_without_chunks(conn: sqlite3.Connection, limit: int = 200) -> list[sqlite3.Row]:
    """还没有分块的非重复条目（正文优先，没正文就用标题+摘要）。"""
    return conn.execute(
        """
        SELECT i.id, i.title, i.content,
               COALESCE(i.summary_ai, i.summary_raw, '') AS summary
        FROM items i
        LEFT JOIN chunks c ON c.item_id = i.id
        WHERE i.status != 'duplicate' AND c.id IS NULL
        ORDER BY i.id
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def get_unvectorized_chunks(conn: sqlite3.Connection, limit: int = 500) -> list[sqlite3.Row]:
    """未向量化的块（带上条目标题：向量化时每块都拼标题，保住标题信号）。"""
    return conn.execute(
        """
        SELECT c.id, c.text, i.title
        FROM chunks c
        JOIN items i ON i.id = c.item_id
        WHERE c.vector IS NULL
        ORDER BY c.id
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def set_chunk_vector(conn: sqlite3.Connection, chunk_id: int, vector: bytes) -> None:
    conn.execute("UPDATE chunks SET vector = ? WHERE id = ?", (vector, chunk_id))
    conn.commit()


def load_chunk_embeddings(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """加载全部已向量化块及其条目信息，用于内存内余弦检索。"""
    return conn.execute(
        """
        SELECT c.id AS chunk_id, c.text AS chunk_text, c.vector,
               i.id AS item_id, i.source, i.title, i.url,
               i.published_at, i.fetched_at
        FROM chunks c
        JOIN items i ON i.id = c.item_id
        WHERE c.vector IS NOT NULL AND i.status != 'duplicate'
        """
    ).fetchall()


def fts_search(conn: sqlite3.Connection, query: str, limit: int = 10) -> list[tuple[int, float]]:
    """FTS5 关键词检索（OR 语义 + bm25 排序），返回 (chunk_id, bm25 分数)。

    AND 语义对自然语言提问太苛刻（任一词缺失即零结果），
    故清洗标点后按 OR 组合，交给 bm25 排序，由 RRF 与向量路融合制衡。
    """
    terms = []
    for token in query.split():
        cleaned = re.sub(r"[^\w]+", "", token)
        if len(cleaned) >= 3:  # trigram 最小匹配长度
            terms.append(cleaned)
    if not terms:
        return []
    match = " OR ".join(f'"{t}"' for t in terms)
    try:
        return [
            (row["rowid"], row["rank"])
            for row in conn.execute(
                "SELECT rowid, rank FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY rank LIMIT ?",
                (match, limit),
            ).fetchall()
        ]
    except sqlite3.OperationalError:  # 查询语法不被接受时降级为空，向量路兜底
        return []


def get_chunks_by_ids(conn: sqlite3.Connection, chunk_ids: list[int]) -> dict[int, sqlite3.Row]:
    """按 id 批量取块及条目信息，返回 {chunk_id: row}。"""
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" * len(chunk_ids))
    rows = conn.execute(
        f"""
        SELECT c.id AS chunk_id, c.text AS chunk_text,
               i.id AS item_id, i.source, i.title, i.url,
               i.published_at, i.fetched_at
        FROM chunks c
        JOIN items i ON i.id = c.item_id
        WHERE c.id IN ({placeholders}) AND i.status != 'duplicate'
        """,
        chunk_ids,
    ).fetchall()
    return {row["chunk_id"]: row for row in rows}


def count_embeddings(conn: sqlite3.Connection) -> int:
    """已向量化块数（对外仍叫 embeddings，实际粒度是 chunk）。"""
    return conn.execute("SELECT COUNT(*) FROM chunks WHERE vector IS NOT NULL").fetchone()[0]
