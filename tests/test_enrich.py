"""enrich 相关纯逻辑测试（不调真实 API）。"""
from intel_hub.db import connect
from intel_hub.enrich import build_prompt
from intel_hub.fetcher import Entry
from intel_hub.db import insert_entries
from intel_hub.llm import parse_json


def test_parse_json_tolerates_code_fence():
    assert parse_json('```json\n{"items": []}\n```') == {"items": []}
    assert parse_json('{"a": 1}') == {"a": 1}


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
