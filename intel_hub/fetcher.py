"""RSS/Atom 抓取。"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from html import unescape

import feedparser
import httpx

USER_AGENT = "intel-hub/0.1 (personal feed aggregator)"


@dataclass
class Entry:
    source: str
    title: str
    url: str
    author: str | None
    published_at: str | None  # ISO 8601
    summary: str | None


def fetch_source(name: str, url: str, timeout: float = 15.0) -> list[Entry]:
    """抓取单个信息源，返回解析后的条目列表。"""
    resp = httpx.get(
        url,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )
    resp.raise_for_status()
    feed = feedparser.parse(resp.content)

    entries = []
    for e in feed.entries:
        link = getattr(e, "link", None)
        title = getattr(e, "title", None)
        if not link or not title:
            continue
        entries.append(
            Entry(
                source=name,
                title=title.strip(),
                url=link.strip(),
                author=getattr(e, "author", None),
                published_at=_parse_time(e),
                summary=_clean_html(getattr(e, "summary", None)),
            )
        )
    return entries


def _parse_time(entry) -> str | None:
    parsed = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if not parsed:
        return None
    return datetime.fromtimestamp(time.mktime(parsed), tz=timezone.utc).isoformat()


def _clean_html(raw: str | None, limit: int = 500) -> str | None:
    """剥掉 HTML 标签并截断，摘要只留纯文本。"""
    if not raw:
        return None
    text = unescape(re.sub(r"<[^>]+>", "", raw))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] if text else None
