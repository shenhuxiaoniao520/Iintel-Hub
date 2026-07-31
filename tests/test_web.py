"""Web API 测试（用临时库 + TestClient，不碰真实数据与 API）。"""
import pytest
from fastapi.testclient import TestClient

from intel_hub.db import connect, insert_entries
from intel_hub.fetcher import Entry
from intel_hub.web import create_app


def _make_client(tmp_path) -> TestClient:
    db = tmp_path / "test.db"
    conn = connect(db)
    insert_entries(conn, [
        Entry(source="测试源", title="测试标题", url="https://a.com/1",
              author=None, published_at=None, summary="原始摘要"),
        Entry(source="测试源", title="另一条苹果新闻", url="https://a.com/2",
              author=None, published_at=None, summary="关于苹果的摘要"),
    ])
    conn.execute(
        "UPDATE items SET score=9.5, summary_ai='AI 摘要', status='scored' WHERE url='https://a.com/1'"
    )
    conn.commit()
    conn.close()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f'sources: []\ndb_path: "{db.as_posix()}"\n', encoding="utf-8")
    return TestClient(create_app(str(cfg)))


def test_api_items(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/api/items")
    assert resp.status_code == 200
    item = resp.json()["items"][0]
    assert item["score"] == 9.5
    assert item["summary"] == "AI 摘要"


def test_api_items_search(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/api/items", params={"q": "苹果"})
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) == 1
    assert items[0]["title"] == "另一条苹果新闻"


def test_api_stats(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["items"] == 2
    assert data["high_score"] == 1
    assert data["sources"] == 1
    assert data["recent_24h"] == 2


def test_api_ask(tmp_path, monkeypatch):
    fake_sources = [{"index": 1, "title": "t", "source": "s", "url": "u", "similarity": 0.9}]
    monkeypatch.setattr("intel_hub.web.rag.ask",
                        lambda conn, q, top_k: ("这是答案[1]", fake_sources))
    client = _make_client(tmp_path)
    resp = client.post("/api/ask", json={"question": "什么问题？"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "这是答案[1]"
    assert resp.json()["sources"][0]["similarity"] == 0.9


def test_api_digest(tmp_path, monkeypatch):
    monkeypatch.setattr("intel_hub.digest.llm.chat_json", lambda sys, user: {
        "overview": "今日总览",
        "picks": [{"index": 1, "comment": "值得关注"}],
    })
    client = _make_client(tmp_path)
    resp = client.post("/api/digest", json={"min_score": 7.0, "limit": 20})
    assert resp.status_code == 200
    data = resp.json()
    assert data["overview"] == "今日总览"
    assert data["items"][0]["comment"] == "值得关注"


def test_api_digest_filters_no_match(tmp_path, monkeypatch):
    client = _make_client(tmp_path)
    # 筛选不存在的来源，应返回空提示而不是报错
    resp = client.post("/api/digest", json={"source": "不存在的源"})
    assert resp.status_code == 200
    assert resp.json()["items"] == []


def test_api_sources(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/api/sources")
    assert resp.status_code == 200
    assert resp.json()["sources"] == ["测试源"]


def test_index_page(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "intel-hub" in resp.text
