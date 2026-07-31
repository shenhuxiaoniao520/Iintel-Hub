"""去重逻辑测试：同一 URL 重复抓取不应重复入库。"""
from intel_hub.db import connect, count_items, insert_entries
from intel_hub.fetcher import Entry


def make_entry(url: str, title: str = "标题") -> Entry:
    return Entry(
        source="测试源",
        title=title,
        url=url,
        author=None,
        published_at=None,
        summary=None,
    )


def test_same_url_inserted_once():
    conn = connect(":memory:")
    entries = [make_entry("https://example.com/a"), make_entry("https://example.com/b")]

    assert insert_entries(conn, entries) == 2
    # 模拟第二轮抓取：一条老数据 + 一条新数据
    again = [make_entry("https://example.com/a"), make_entry("https://example.com/c")]
    assert insert_entries(conn, again) == 1
    assert count_items(conn) == 3
