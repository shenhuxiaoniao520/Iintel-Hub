"""enrich 相关纯逻辑测试（不调真实 API）。"""
from intel_hub.db import connect
from intel_hub.enrich import build_prompt
from intel_hub.fetcher import Entry
from intel_hub.db import insert_entries
from intel_hub.llm import parse_json


def test_parse_json_tolerates_code_fence():
    assert parse_json('```json\n{"items": []}\n```') == {"items": []}
    assert parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_salvages_embedded_block():
    """模型在 JSON 前后输出废话时，能提取出最外层 JSON 块。"""
    messy = '好的，这是结果：{"items": [{"index": 1, "score": 8, "summary": "x"}]} 希望对你有帮助'
    assert parse_json(messy)["items"][0]["score"] == 8


def test_parse_json_raises_llm_error_on_garbage():
    import pytest
    from intel_hub.llm import LLMError
    with pytest.raises(LLMError):
        parse_json("完全不是 JSON 的内容")


def test_enrich_skips_failed_batch(monkeypatch):
    """单批重试后仍失败只跳过该批，其余批次正常处理。"""
    from intel_hub import llm
    from intel_hub.config import Config
    from intel_hub.enrich import enrich_pending
    from pathlib import Path

    conn = connect(":memory:")
    entries = [
        Entry(source="源", title=f"标题{i}", url=f"https://a.com/{i}",
              author=None, published_at=None, summary="摘要")
        for i in range(25)  # 3 批：10 + 10 + 5
    ]
    insert_entries(conn, entries)

    calls = {"n": 0}

    def fake_chat(system, user, **kw):
        calls["n"] += 1
        if calls["n"] <= 2:  # 第一批调用 + 重试都失败
            raise llm.LLMError("模型输出的 JSON 无法解析")
        return {"items": [{"index": i, "score": 7, "summary": "s"} for i in range(1, 11)]}

    monkeypatch.setattr(llm, "chat_json", fake_chat)
    config = Config(sources=[], interest_profile="测试", fetch_interval_minutes=60,
                    db_path=Path(":memory:"))

    done = enrich_pending(config, conn)
    assert done == 15  # 第一批 10 条被跳过，后两批 15 条成功
    assert conn.execute("SELECT COUNT(*) FROM items WHERE status='scored'").fetchone()[0] == 15


def test_build_prompt_numbers_items():
    conn = connect(":memory:")
    insert_entries(conn, [
        Entry(source="源A", title="标题一", url="https://a.com/1",
              author=None, published_at=None, summary="摘要一"),
        Entry(source="源B", title="标题二", url="https://b.com/2",
              author=None, published_at=None, summary=None),
    ])
    rows = conn.execute(
        "SELECT id, source, title, summary_raw FROM items ORDER BY id"
    ).fetchall()
    prompt = build_prompt(rows)
    assert "1. [源A] 标题一" in prompt
    assert "原文摘要：摘要一" in prompt
    assert "2. [源B] 标题二" in prompt
