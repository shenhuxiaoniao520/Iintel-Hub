"""定时调度：周期性自动执行 抓取 -> 去重 -> LLM 打分。"""
from __future__ import annotations

from datetime import datetime

from apscheduler.schedulers.blocking import BlockingScheduler

from .config import Config
from .db import connect, count_items
from .enrich import enrich_pending
from .pipeline import run_fetch


def _job(config: Config) -> None:
    now = datetime.now().strftime("%H:%M:%S")
    print(f"\n[{now}] 开始一轮抓取...", flush=True)
    conn = connect(config.db_path)  # 每轮新建连接，避免 sqlite 跨线程问题
    try:
        stats = run_fetch(config, conn)
        new_total = sum(v for v in stats.values() if isinstance(v, int))
        print(f"[{now}] 新增 {new_total} 条，相似去重 {stats.get('_duplicates', 0)} 条", flush=True)
        done = enrich_pending(config, conn)
        print(f"[{now}] 打分完成 {done} 条，库内共 {count_items(conn)} 条", flush=True)
    except Exception as exc:  # 单轮失败不影响后续调度
        print(f"[{now}] 本轮失败: {exc}", flush=True)
    finally:
        conn.close()


def run_daemon(config: Config) -> None:
    scheduler = BlockingScheduler()
    scheduler.add_job(
        _job,
        "interval",
        minutes=config.fetch_interval_minutes,
        args=[config],
        next_run_time=datetime.now(),  # 启动立即跑第一轮
    )
    print(f"调度器已启动，每 {config.fetch_interval_minutes} 分钟一轮。Ctrl+C 停止。")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("调度器已停止。")
