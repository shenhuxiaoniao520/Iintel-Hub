"""Web API 测试（用临时库 + TestClient，不碰真实数据与 API）。"""
import pytest
from fastapi.testclient import TestClient

from intel_hub.db import connect, insert_entries
from intel_hub.fetcher import Entry
from intel_hub.web import create_app


def _make_client(tmp_path, n_items: int = 2) -> TestClient:
    db = tmp_path / "test.db"
    conn = connect(db)
    entries = [
        Entry(source="测试源", title=f"标题{i}", url=f"https://a.com/{i}",
              author=None, published_at=None, summary=f"摘要{i}")
        for i in range(1, n_items + 1)
    ]
    insert_entries(conn, entries)
    conn.execute(
        "UPDATE items SET score=9.5, summary_ai='AI 摘要', category='AI与大模型',"
        " status='scored' WHERE url='https://a.com/1'"
    )
    conn.execute(
        "UPDATE items SET score=5.0, category='财经与商业', status='scored' WHERE url='https://a.com/2'"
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
    data = resp.json()
    assert data["items"][0]["score"] == 9.5
    assert data["items"][0]["category"] == "AI与大模型"
    assert data["total"] == 2
    assert data["page"] == 1


def test_api_items_pagination(tmp_path):
    client = _make_client(tmp_path, n_items=30)
    page1 = client.get("/api/items", params={"page": 1, "page_size": 10}).json()
    page2 = client.get("/api/items", params={"page": 2, "page_size": 10}).json()
    page3 = client.get("/api/items", params={"page": 3, "page_size": 10}).json()
    assert len(page1["items"]) == 10
    assert len(page2["items"]) == 10
    assert len(page3["items"]) == 10
    assert page1["total"] == 30
    # 两页内容不重复
    urls1 = {it["url"] for it in page1["items"]}
    urls2 = {it["url"] for it in page2["items"]}
    assert not urls1 & urls2


def test_api_items_search_and_category(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/api/items", params={"q": "标题2"})
    assert len(resp.json()["items"]) == 1

    resp = client.get("/api/items", params={"category": "AI与大模型"})
    items = resp.json()["items"]
    assert len(items) == 1
    assert items[0]["category"] == "AI与大模型"
    assert resp.json()["total"] == 1


def test_api_categories(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/api/categories")
    assert resp.status_code == 200
    assert set(resp.json()["categories"]) == {"AI与大模型", "财经与商业"}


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
    fake_sources = [{"index": 1, "title": "t", "source": "s", "url": "u",
                     "similarity": 0.9, "match_type": "vector"}]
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
    # 筛选不存在的领域，应返回空提示而不是报错
    resp = client.post("/api/digest", json={"category": "不存在的领域"})
    assert resp.status_code == 200
    assert resp.json()["items"] == []


def test_index_page(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "intel-hub" in resp.text
