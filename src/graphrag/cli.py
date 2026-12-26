"""Command line interface: ``graphrag ingest|query|stats|serve``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .engine import GraphRAGEngine


def _engine(args: argparse.Namespace) -> GraphRAGEngine:
    return GraphRAGEngine(data_dir=args.data_dir, embedder=getattr(args, "embedder", "hashing"))


def cmd_ingest(args: argparse.Namespace) -> int:
    engine = _engine(args)
    results = []
    if args.paths:
        results.append(engine.ingest_paths(args.paths, kind=None if args.kind == "auto" else args.kind))
    if args.text is not None:
        results.append(engine.ingest_text(args.text, source_id=args.source_id, title=args.title, kind=args.kind))
    if not results:
        print("Nothing to ingest: pass --path/--paths or --text", file=sys.stderr)
        return 2
    ingested = [item for res in results for item in res.get("ingested", [])]
    skipped = [item for res in results for item in res.get("skipped", [])]
    print(json.dumps({"ingested": ingested, "skipped": skipped, "stats": engine.stats()}, indent=2))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    engine = _engine(args)
    result = engine.query(
        args.question,
        top_k=args.top_k,
        hops=args.hops,
        use_reranker=False if args.no_reranker else None,
        use_llm=True if args.llm else None,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    print(f"Q: {result['query']}\n")
    print(f"A ({result['mode']}): {result['answer']}\n")
    print("Citations:")
    for cit in result["citations"]:
        print(f"  - {cit['citation']}  ({cit['title']}, {cit['kind']})")
    if result["graph_paths"]:
        print("\nGraph paths:")
        for path in result["graph_paths"][:5]:
            print(f"  - {path['text']}")
    print("\nStats:", json.dumps(result["stats"]))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    engine = _engine(args)
    print(json.dumps(engine.stats(), indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .api import create_app

    import uvicorn

    application = create_app(data_dir=args.data_dir, embedder=args.embedder, use_reranker=not args.no_reranker)
    uvicorn.run(application, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="graphrag", description="Hybrid GraphRAG engine for docs and logs")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest files, directories or raw text")
    p_ing.add_argument("--data-dir", default="data")
    p_ing.add_argument("--embedder", default="hashing")
    p_ing.add_argument("--path", dest="paths", action="append", help="File or directory (repeatable)")
    p_ing.add_argument("--text", default=None, help="Raw text to ingest")
    p_ing.add_argument("--source-id", default=None)
    p_ing.add_argument("--title", default=None)
    p_ing.add_argument("--kind", default="auto", choices=["auto", "doc", "log"])
    p_ing.set_defaults(func=cmd_ingest)

    p_q = sub.add_parser("query", help="Ask a question against the indexed corpus")
    p_q.add_argument("question")
    p_q.add_argument("--data-dir", default="data")
    p_q.add_argument("--embedder", default="hashing")
    p_q.add_argument("--top-k", type=int, default=8)
    p_q.add_argument("--hops", type=int, default=None)
    p_q.add_argument("--no-reranker", action="store_true")
    p_q.add_argument("--llm", action="store_true", help="Try the configured LLM endpoint (falls back to extractive)")
    p_q.add_argument("--json", action="store_true")
    p_q.set_defaults(func=cmd_query)

    p_s = sub.add_parser("stats", help="Show index statistics")
    p_s.add_argument("--data-dir", default="data")
    p_s.add_argument("--embedder", default="hashing")
    p_s.set_defaults(func=cmd_stats)

    p_srv = sub.add_parser("serve", help="Run the FastAPI server")
    p_srv.add_argument("--data-dir", default="data")
    p_srv.add_argument("--embedder", default="hashing")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--no-reranker", action="store_true")
    p_srv.set_defaults(func=cmd_serve)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
