"""评估体系：检索命中率 & 评分一致率。

evals/*.json 中的用例基于真实语料人工设计/标注，
expect_url_contains 用 URL 特征子串定位目标条目（对 URL 参数变化稳健）。
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from . import rag

EVALS_DIR = Path(__file__).parent.parent / "evals"


def load_cases(name: str) -> list[dict]:
    return json.loads((EVALS_DIR / name).read_text(encoding="utf-8"))


def eval_retrieval(conn: sqlite3.Connection, cases: list[dict], top_k: int = 5) -> dict:
    """每个问题检索 top_k，目标条目命中即算成功。返回命中率与逐条明细。"""
    results, hits = [], 0
    for case in cases:
        found = rag.retrieve(conn, case["question"], top_k)
        urls = [row["url"] for row, _ in found]
        hit = any(case["expect_url_contains"] in u for u in urls)
        hits += hit
        results.append({"question": case["question"], "hit": hit, "top_urls": urls[:3]})
    total = len(cases)
    return {
        "total": total,
        "hits": hits,
        "hit_rate": hits / total if total else 0.0,
        "cases": results,
    }


def eval_scoring(conn: sqlite3.Connection, cases: list[dict], threshold: float = 7.0) -> dict:
    """对照人工标注，统计评分（>=threshold 判相关）的混淆矩阵与一致率。"""
    tp = fp = tn = fn = 0
    disagreements = []
    for case in cases:
        row = conn.execute(
            "SELECT title, score FROM items WHERE url LIKE ?",
            (f"%{case['expect_url_contains']}%",),
        ).fetchone()
        if not row:
            continue
        predicted = row["score"] >= threshold
        actual = case["relevant"]
        tp += predicted and actual
        fp += predicted and not actual
        tn += (not predicted) and (not actual)
        fn += (not predicted) and actual
        if predicted != actual:
            disagreements.append({
                "title": row["title"],
                "score": row["score"],
                "expected_relevant": actual,
            })
    n = tp + fp + tn + fn
    return {
        "threshold": threshold,
        "total": n,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "agreement": (tp + tn) / n if n else 0.0,
        "disagreements": disagreements,
    }
