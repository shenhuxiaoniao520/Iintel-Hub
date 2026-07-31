"""标题相似度去重测试。"""
from intel_hub.db import connect, insert_entries
from intel_hub.dedup import dedup_recent, normalize_title, similarity
from intel_hub.fetcher import Entry


def _entry(url: str, title: str) -> Entry:
    return Entry(source="源", title=title, url=url,
                 author=None, published_at=None, summary=None)


def test_normalize_title_ignores_punctuation_and_case():
    assert normalize_title("DeepSeek-V4 发布!") == normalize_title("deepseek v4发布")


def test_similarity_detects_near_duplicate():
    a = "苹果发布新款iPhone 18，搭载A20芯片"
    b = "苹果发布新款 iPhone 18：搭载 A20 芯片"
    assert similarity(a, b) > 0.65
    c = "谷歌宣布Gemini模型升级"
    assert similarity(a, c) < 0.3


def test_dedup_recent_marks_duplicate():
    conn = connect(":memory:")
    insert_entries(conn, [_entry("https://a.com/1", "苹果发布新款iPhone 18")])
    conn.execute("UPDATE items SET status='scored'")  # 模拟第一条已处理
    insert_entries(conn, [_entry("https://b.com/2", "苹果发布新款 iPhone 18！")])

    assert dedup_recent(conn) == 1
    row = conn.execute(
        "SELECT status, duplicate_of FROM items WHERE url='https://b.com/2'"
    ).fetchone()
    assert row["status"] == "duplicate"
    assert row["duplicate_of"] == 1


def test_dedup_keeps_distinct_news():
    conn = connect(":memory:")
    insert_entries(conn, [_entry("https://a.com/1", "苹果发布新款iPhone 18")])
    conn.execute("UPDATE items SET status='scored'")
    insert_entries(conn, [_entry("https://b.com/2", "谷歌宣布Gemini模型升级")])

    assert dedup_recent(conn) == 0
    assert conn.execute(
        "SELECT status FROM items WHERE url='https://b.com/2'"
    ).fetchone()["status"] == "new"
