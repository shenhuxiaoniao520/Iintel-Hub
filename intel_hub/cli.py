"""命令行入口：fetch / enrich / content / embed / ask / list / stats / eval / run / serve。"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

from .config import load_config
from .db import connect, count_embeddings, count_items, list_items
from .enrich import enrich_pending
from .evaluator import eval_retrieval, eval_scoring, load_cases
from .pipeline import fetch_contents, run_fetch
from .rag import ask, embed_pending_items, index_pending_items
from .scheduler import run_daemon


def main() -> None:
    load_dotenv()  # 从 .env 读取 DEEPSEEK_API_KEY 等配置

    parser = argparse.ArgumentParser(prog="intel-hub", description="个人情报聚合系统")
    parser.add_argument("-c", "--config", default="config.yaml", help="配置文件路径")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="抓取所有信息源并入库（含相似度去重）")

    enrich_parser = sub.add_parser("enrich", help="LLM 打分并生成摘要")
    enrich_parser.add_argument("-n", "--limit", type=int, default=50)

    content_parser = sub.add_parser("content", help="抓取条目正文（全文索引前置）")
    content_parser.add_argument("-n", "--limit", type=int, default=30)

    sub.add_parser("embed", help="分块并建立向量索引（RAG 前置）")

    ask_parser = sub.add_parser("ask", help="向知识库提问")
    ask_parser.add_argument("question", help="你的问题")
    ask_parser.add_argument("-k", "--top-k", type=int, default=5)

    list_parser = sub.add_parser("list", help="查看最近的条目")
    list_parser.add_argument("-n", "--limit", type=int, default=20)
    list_parser.add_argument("--top", action="store_true", help="按评分排序")

    sub.add_parser("stats", help="查看库内总条数")
    sub.add_parser("eval", help="运行评估：检索命中率 + 评分一致率")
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
    elif args.command == "content":
        done = fetch_contents(conn, limit=args.limit)
        print(f"\n完成，本轮抓取正文 {done} 条。")
    elif args.command == "embed":
        chunked = index_pending_items(conn)
        total = 0
        while True:  # 分批处理，避免一次性载入过多
            n = embed_pending_items(conn, limit=500)
            total += n
            if n < 500:
                break
            print(f"  已向量化 {total} 块 ...")
        print(f"\n完成：新分块 {chunked} 条，向量化 {total} 块，索引共 {count_embeddings(conn)} 块。")
    elif args.command == "ask":
        answer, sources = ask(conn, args.question, top_k=args.top_k)
        print(f"\n{answer}\n")
        if sources:
            print("引用来源：")
            for s in sources:
                match = f"相似度 {s['similarity']}" if s.get("match_type") == "vector" else "关键词命中"
                print(f"  [{s['index']}] {s['title']}（{s['source']}，{match}）")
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
        print(f"库内共 {count_items(conn)} 条，向量索引 {count_embeddings(conn)} 块。")
    elif args.command == "eval":
        print("=== 检索评估（top-5 命中率）===")
        ret = eval_retrieval(conn, load_cases("retrieval_cases.json"))
        for case in ret["cases"]:
            print(f"  {'✓' if case['hit'] else '✗'} {case['question']}")
        print(f"命中率: {ret['hits']}/{ret['total']} = {ret['hit_rate']:.0%}\n")

        print("=== 评分评估（阈值 7 分，对照人工标注）===")
        sco = eval_scoring(conn, load_cases("scoring_cases.json"))
        print(f"一致率: {sco['tp'] + sco['tn']}/{sco['total']} = {sco['agreement']:.0%}"
              f"（TP={sco['tp']} FP={sco['fp']} TN={sco['tn']} FN={sco['fn']}）")
        if sco["disagreements"]:
            print("不一致条目：")
            for d in sco["disagreements"]:
                print(f"  ★{d['score']}（应为{'相关' if d['expected_relevant'] else '不相关'}）{d['title'][:40]}")
    elif args.command == "run":
        run_daemon(config)
    elif args.command == "serve":
        import uvicorn

        from .web import create_app

        print(f"Web 界面启动: http://{args.host}:{args.port}")
        uvicorn.run(create_app(args.config), host=args.host, port=args.port)
