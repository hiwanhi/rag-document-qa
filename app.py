"""Command-line entry point: build index, ask once, or interactive chat.

Usage:
    python app.py ingest sample_docs        # build/update the index
    python app.py ask "your question"        # ask a single question
    python app.py chat                       # enter interactive Q&A
"""
from __future__ import annotations

import argparse
import json
import sys


def cmd_ingest(args: argparse.Namespace) -> None:
    from src.ingest import build_index

    stats = build_index(args.source)
    print("Index built:")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def cmd_ask(args: argparse.Namespace) -> None:
    from src.query import RagEngine

    engine = RagEngine()
    ans = engine.ask(args.question)
    _print_answer(ans)


def cmd_chat(_: argparse.Namespace) -> None:
    from src.query import RagEngine

    engine = RagEngine()
    print("Interactive Q&A (type q or quit to exit)\n")
    while True:
        try:
            q = input("you> ").strip()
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
        except Exception as err:  # CLI-level guard: a single error won't end the session
            print(f"[error] {err}\n")


def _print_answer(ans) -> None:
    print(f"\nAnswer: {ans.answer}\n")
    print("Sources:")
    for s in ans.sources:
        print(f"  - {s['source']} (chunk {s['chunk_index']}, score {s['score']})")
    print(f"\nTokens used so far: {ans.tokens_used['total_tokens']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG document Q&A tool")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="build an index from a docs directory")
    p_ingest.add_argument("source", help="document file or directory path")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="ask a single question")
    p_ask.add_argument("question", help="your question")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="interactive Q&A")
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
