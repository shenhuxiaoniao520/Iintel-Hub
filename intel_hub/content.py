"""正文抓取与文本分块。

合规说明：只抓公开页面、每轮限量、串行带间隔，频率与正常浏览相当；
仍遵循 robots 精神——正文只用于个人知识库检索，不二次分发。
"""
from __future__ import annotations

import re

import httpx
import trafilatura

USER_AGENT = "intel-hub/0.3 (personal knowledge base)"

MAX_CONTENT_CHARS = 8000  # 截断超长正文，控制索引与上下文成本


def fetch_article_text(url: str, timeout: float = 20.0) -> str | None:
    """抓取并抽取正文（去导航/广告/页脚）。失败返回 None，调用方降级到摘要。"""
    try:
        resp = httpx.get(
            url, timeout=timeout,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )
        resp.raise_for_status()
    except Exception:
        return None
    text = trafilatura.extract(resp.text, include_comments=False, include_tables=False)
    if not text:
        return None
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:MAX_CONTENT_CHARS]


def chunk_text(text: str, max_chars: int = 500, overlap: int = 50) -> list[str]:
    """按段落分块：超长段落先硬切（带重叠），再贪心打包到 max_chars。

    中文按字符数切即可；重叠保证跨块边界的句子不丢上下文。
    """
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]

    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            pieces.append(para)
        else:
            start = 0
            while start < len(para):
                pieces.append(para[start : start + max_chars])
                start += max_chars - overlap

    chunks, current = [], ""
    for piece in pieces:
        candidate = f"{current}\n{piece}" if current else piece
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks
