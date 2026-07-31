"""LLM 筛选打分与摘要：把原始条目加工成"值不值得看"的情报。"""
from __future__ import annotations

import sqlite3

from . import llm
from .config import Config

BATCH_SIZE = 10  # 每次调用处理的条目数，兼顾成本与稳定性

SYSTEM_PROMPT = """你是个人信息筛选助手。请根据用户的兴趣画像，对每条资讯给出 0-10 的相关度评分（0=完全无关，10=必读），并写 2-3 句中文摘要。

摘要要求：直接陈述事实与要点（谁、做了什么、结果如何），
禁止出现"对关注……的用户""必读""极具价值""值得阅读"这类推销式套话。

用户兴趣画像：
{profile}

只输出 JSON，格式：{{"items": [{{"index": 序号, "score": 分数, "summary": "摘要"}}]}}"""


def build_prompt(items: list[sqlite3.Row]) -> str:
    """把一批条目拼成编号列表，供模型逐条评估。"""
    lines = ["请评估以下资讯：\n"]
    for i, row in enumerate(items, 1):
        lines.append(f"{i}. [{row['source']}] {row['title']}")
        if row["summary_raw"]:
            lines.append(f"   原文摘要：{row['summary_raw']}")
    return "\n".join(lines)


def _chat_with_retry(system: str, user: str, retries: int = 1) -> dict:
    """批量调用失败时重试一次（模型偶尔输出非法 JSON 或网络抖动）。"""
    for attempt in range(retries + 1):
        try:
            return llm.chat_json(system, user)
        except Exception:
            if attempt >= retries:
                raise


def enrich_pending(config: Config, conn: sqlite3.Connection, limit: int = 50) -> int:
    """对 status='new' 的条目逐批调用 LLM，写入评分与摘要。返回成功处理的条数。

    单批失败（重试后仍失败）只跳过该批，不影响其余批次和后续流水线环节。
    """
    rows = conn.execute(
        "SELECT id, source, title, summary_raw FROM items WHERE status='new' ORDER BY id LIMIT ?",
        (limit,),
    ).fetchall()
    if not rows:
        return 0

    system = SYSTEM_PROMPT.format(profile=config.interest_profile.strip())
    done = 0
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
        try:
            result = _chat_with_retry(system, build_prompt(batch))
        except Exception as exc:
            print(f"  第 {i // BATCH_SIZE + 1} 批（{len(batch)} 条）处理失败，已跳过: {exc}")
            continue
        by_index = {int(it["index"]): it for it in result.get("items", [])}
        for j, row in enumerate(batch, 1):
            item = by_index.get(j)
            if not item:
                continue
            conn.execute(
                "UPDATE items SET score=?, summary_ai=?, status='scored' WHERE id=?",
                (float(item["score"]), item["summary"], row["id"]),
            )
            done += 1
        conn.commit()
        print(f"  已处理 {min(i + BATCH_SIZE, len(rows))}/{len(rows)} ...")
    return done
