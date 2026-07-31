"""定时调度：周期性自动执行完整流水线（抓取→去重→打分→索引）。"""
from __future__ import annotations

from datetime import datetime

from apscheduler.schedulers.blocking import BlockingScheduler

from .config import Config
from .db import connect, count_embeddings, count_items
from .pipeline import run_full


def _job(config: Config) -> None:
    now = datetime.now().strftime("%H:%M:%S")
    print(f"\n[{now}] 开始一轮抓取...", flush=True)
    conn = connect(config.db_path)  # 每轮新建连接，避免 sqlite 跨线程问题
    try:
        stats = run_full(config, conn)
        new_total = sum(v for k, v in stats.items() if isinstance(v, int) and not k.startswith("_"))
        print(
            f"[{now}] 新增 {new_total}，去重 {stats.get('_duplicates', 0)}，"
            f"打分 {stats.get('_scored', 0)}，正文 {stats.get('_content', 0)}，"
            f"分块 {stats.get('_chunked', 0)}，索引 {stats.get('_embedded', 0)}，"
            f"库内共 {count_items(conn)} 条 / 索引 {count_embeddings(conn)} 块",
            flush=True,
        )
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
