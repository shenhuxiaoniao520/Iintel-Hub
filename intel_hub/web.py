"""FastAPI Web 界面：导读 + 榜单（翻页/领域筛选）+ 搜索 + 知识库问答 + 一键运行。"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import rag
from .config import load_config
from .db import (
    connect,
    count_embeddings,
    count_feed_items,
    count_high_score,
    count_items,
    count_recent,
    count_sources,
    list_categories,
    list_items,
    list_sources,
)
from .digest import build_digest
from .pipeline import run_full

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


class DigestRequest(BaseModel):
    hours: int | None = None      # 时间范围：24/72/168，None=全部
    source: str | None = None     # 限定信息源，None=全部
    category: str | None = None   # 限定领域，None=全部
    min_score: float = 7.0        # 评分门槛
    keyword: str | None = None    # 关键词过滤
    limit: int = 20               # 参与生成的条数


def _row_to_dict(row) -> dict:
    return {
        "source": row["source"],
        "title": row["title"],
        "url": row["url"],
        "time": (row["published_at"] or row["fetched_at"] or "")[:16],
        "score": row["score"],
        "summary": row["summary_ai"],
        "category": row["category"],
    }


def create_app(config_path: str = "config.yaml") -> FastAPI:
    config = load_config(config_path)
    app = FastAPI(title="intel-hub", version="0.4.0")

    @app.get("/api/items")
    def api_items(
        sort: str = "top",
        page: int = 1,
        page_size: int = 20,
        q: str | None = None,
        category: str | None = None,
    ):
        conn = connect(config.db_path)
        try:
            page = max(page, 1)
            page_size = min(max(page_size, 1), 100)
            rows = list_items(
                conn,
                limit=page_size,
                offset=(page - 1) * page_size,
                order_by_score=(sort == "top"),
                search=q,
                category=category,
            )
            return {
                "items": [_row_to_dict(r) for r in rows],
                "total": count_feed_items(conn, search=q, category=category),
                "page": page,
                "page_size": page_size,
            }
        finally:
            conn.close()

    @app.get("/api/stats")
    def api_stats():
        conn = connect(config.db_path)
        try:
            return {
                "items": count_items(conn),
                "embeddings": count_embeddings(conn),
                "recent_24h": count_recent(conn, 24),
                "high_score": count_high_score(conn, 8.0),
                "sources": count_sources(conn),
            }
        finally:
            conn.close()

    @app.get("/api/sources")
    def api_sources():
        conn = connect(config.db_path)
        try:
            return {"sources": list_sources(conn)}
        finally:
            conn.close()

    @app.get("/api/categories")
    def api_categories():
        conn = connect(config.db_path)
        try:
            return {"categories": list_categories(conn)}
        finally:
            conn.close()

    @app.post("/api/ask")
    def api_ask(req: AskRequest):
        conn = connect(config.db_path)
        try:
            answer, sources = rag.ask(conn, req.question, req.top_k)
            return {"answer": answer, "sources": sources}
        finally:
            conn.close()

    @app.post("/api/digest")
    def api_digest(req: DigestRequest):
        conn = connect(config.db_path)
        try:
            return build_digest(
                conn,
                hours=req.hours,
                source=req.source,
                category=req.category,
                min_score=req.min_score,
                keyword=req.keyword,
                limit=req.limit,
            )
        finally:
            conn.close()

    @app.post("/api/pipeline/run")
    def api_pipeline_run():
        """一键运行完整流水线（抓取→去重→打分→正文→分块→索引），返回各环节统计。"""
        conn = connect(config.db_path)
        try:
            stats = run_full(config, conn)
            return {
                "new": sum(v for k, v in stats.items()
                           if isinstance(v, int) and not k.startswith("_")),
                "duplicates": stats.get("_duplicates", 0),
                "scored": stats.get("_scored", 0),
                "content": stats.get("_content", 0),
                "chunked": stats.get("_chunked", 0),
                "embedded": stats.get("_embedded", 0),
                "failed_sources": [k for k, v in stats.items()
                                   if isinstance(v, str) and not k.startswith("_")],
            }
        finally:
            conn.close()

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app
