"""命令行入口：fetch / enrich / embed / ask / list / stats / run / serve。"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

from .config import load_config
from .db import connect, count_embeddings, count_items, list_items
from .enrich import enrich_pending
from .pipeline import run_fetch
from .rag import ask, embed_pending_items
from .scheduler import run_daemon


def main() -> None:
    load_dotenv()  # 从 .env 读取 DEEPSEEK_API_KEY 等配置

    parser = argparse.ArgumentParser(prog="intel-hub", description="个人情报聚合系统")
    parser.add_argument("-c", "--config", default="config.yaml", help="配置文件路径")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="抓取所有信息源并入库（含相似度去重）")

    enrich_parser = sub.add_parser("enrich", help="LLM 打分并生成摘要")
    enrich_parser.add_argument("-n", "--limit", type=int, default=50)

    sub.add_parser("embed", help="为条目建立向量索引（RAG 前置）")

    ask_parser = sub.add_parser("ask", help="向知识库提问")
    ask_parser.add_argument("question", help="你的问题")
    ask_parser.add_argument("-k", "--top-k", type=int, default=5)

    list_parser = sub.add_parser("list", help="查看最近的条目")
    list_parser.add_argument("-n", "--limit", type=int, default=20)
    list_parser.add_argument("--top", action="store_true", help="按评分排序")

    sub.add_parser("stats", help="查看库内总条数")
    sub.add_parser("run", help="常驻模式：按 config.yaml 的间隔自动循环")

    serve_parser = sub.add_parser("serve", help="启动 Web 界面")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    config = load_config(args.config)
    conn = connect(config.db_path)

    if args.command == "fetch":
        stats = run_fetch(config, conn)
        for name, result in stats.items():
            if name.startswith("_"):
                continue
            print(f"  {name}: +{result}" if isinstance(result, int) else f"  {name}: {result}")
        print(f"  相似度去重: 标记 {stats.get('_duplicates', 0)} 条重复")
        print(f"\n完成，库内共 {count_items(conn)} 条。")
    elif args.command == "enrich":
        done = enrich_pending(config, conn, args.limit)
        print(f"\n完成，本轮打分+摘要 {done} 条。")
    elif args.command == "embed":
        total = 0
        while True:  # 分批处理，避免一次性载入过多
            n = embed_pending_items(conn, limit=200)
            total += n
            if n < 200:
                break
            print(f"  已向量化 {total} 条 ...")
        print(f"\n完成，本轮向量化 {total} 条，索引共 {count_embeddings(conn)} 条。")
    elif args.command == "ask":
        answer, sources = ask(conn, args.question, top_k=args.top_k)
        print(f"\n{answer}\n")
        if sources:
            print("引用来源：")
            for s in sources:
                print(f"  [{s['index']}] {s['title']}（{s['source']}，相似度 {s['similarity']}）")
                print(f"      {s['url']}")
    elif args.command == "list":
        for row in list_items(conn, args.limit, order_by_score=args.top):
            time = (row["published_at"] or row["fetched_at"] or "")[:16]
            score = f" ★{row['score']}" if row["score"] is not None else ""
            print(f"[{time}]{score} {row['source']} | {row['title']}")
            if row["summary_ai"]:
                print(f"    {row['summary_ai']}")
            print(f"    {row['url']}")
    elif args.command == "stats":
        print(f"库内共 {count_items(conn)} 条，向量索引 {count_embeddings(conn)} 条。")
    elif args.command == "run":
        run_daemon(config)
    elif args.command == "serve":
        import uvicorn

        from .web import create_app

        print(f"Web 界面启动: http://{args.host}:{args.port}")
        uvicorn.run(create_app(args.config), host=args.host, port=args.port)
