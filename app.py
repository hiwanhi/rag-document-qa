"""命令行入口：建索引、单次提问、交互式问答。

用法：
    python app.py ingest sample_docs        # 建立/更新索引
    python app.py ask "你的问题"             # 单次提问
    python app.py chat                       # 进入交互式问答
"""
from __future__ import annotations

import argparse
import json
import sys


def cmd_ingest(args: argparse.Namespace) -> None:
    from src.ingest import build_index

    stats = build_index(args.source)
    print("索引建立完成：")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def cmd_ask(args: argparse.Namespace) -> None:
    from src.query import RagEngine

    engine = RagEngine()
    ans = engine.ask(args.question)
    _print_answer(ans)


def cmd_chat(_: argparse.Namespace) -> None:
    from src.query import RagEngine

    engine = RagEngine()
    print("进入交互式问答（输入 q 或 quit 退出）\n")
    while True:
        try:
            q = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"q", "quit", "exit"}:
            break
        if not q:
            continue
        try:
            ans = engine.ask(q)
            _print_answer(ans)
        except Exception as err:  # CLI 层兜底，单次出错不退出会话
            print(f"[出错] {err}\n")


def _print_answer(ans) -> None:
    print(f"\n答案：{ans.answer}\n")
    print("引用来源：")
    for s in ans.sources:
        print(f"  - {s['source']} (chunk {s['chunk_index']}, 相似度 {s['score']})")
    print(f"\n本次累计 token：{ans.tokens_used['total_tokens']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 文档问答工具")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="对文档目录建立索引")
    p_ingest.add_argument("source", help="文档文件或目录路径")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="单次提问")
    p_ask.add_argument("question", help="你的问题")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="交互式问答")
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as err:
        print(f"错误：{err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
