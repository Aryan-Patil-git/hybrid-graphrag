"""Offline evaluation suite for the Hybrid GraphRAG engine.

Ingests the synthetic docs + crash-log corpus in ``sample_data/``, runs every
question in ``eval/queries.json`` under four retrieval configurations, and
reports citation accuracy and multi-hop recall alongside entity/source recall.

Run::

    python eval/evaluate.py
    python eval/evaluate.py --top-k 10 --json-out eval/results.json

Modes:
    bm25              lexical only (Okapi BM25, no reranker, no graph)
    vector            hashed TF-IDF embeddings only (no reranker, no graph)
    hybrid-no-graph   BM25 + vector fused with RRF (no graph)
    full              BM25 + vector + graph k-hop + RRF + overlap reranker
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from graphrag.engine import GraphRAGEngine  # noqa: E402

MODES: dict[str, dict[str, Any]] = {
    "bm25": {"channels": ["bm25"], "use_reranker": False},
    "vector": {"channels": ["vector"], "use_reranker": False},
    "hybrid-no-graph": {"channels": ["bm25", "vector"], "use_reranker": False},
    "full": {"channels": ["bm25", "vector", "graph"], "use_reranker": True},
}


def _contains(haystack: str, needle: str) -> bool:
    return needle.lower() in haystack.lower()


def _evidence_pool(result: dict[str, Any]) -> str:
    parts = [ev.get("text", "") for ev in result.get("retrieved", [])]
    for path in result.get("graph_paths", []):
        parts.append(path.get("text", ""))
        parts.extend(str(n) for n in path.get("nodes", []))
    return "\n".join(parts)


def _chain_coverage(chain: list[str], graph_paths: list[dict[str, Any]]) -> float:
    """Fraction of consecutive ``(u -> v)`` edges covered by returned paths."""
    if len(chain) < 2:
        return 1.0
    pairs = [(chain[i].lower(), chain[i + 1].lower()) for i in range(len(chain) - 1)]
    path_edges: set[tuple[str, str]] = set()
    for path in graph_paths:
        for edge in path.get("edges", []):
            path_edges.add((str(edge.get("source", "")).lower(), str(edge.get("target", "")).lower()))
    covered = sum(1 for pair in pairs if pair in path_edges)
    return covered / len(pairs)


def evaluate_query(engine: GraphRAGEngine, item: dict[str, Any], mode: str, top_k: int) -> dict[str, Any]:
    cfg = MODES[mode]
    result = engine.query(
        item["query"],
        top_k=top_k,
        use_reranker=cfg["use_reranker"],
        channels=cfg["channels"],
    )
    retrieved = result.get("retrieved", [])
    graph_paths = result.get("graph_paths", [])
    pool = _evidence_pool(result)
    answer = result.get("answer", "")

    retrieved_sources = {ev.get("source_id") for ev in retrieved}
    expected_sources = list(item.get("expected_sources", []))
    sources_found = [s for s in expected_sources if s in retrieved_sources]
    source_recall = (len(sources_found) / len(expected_sources)) if expected_sources else 1.0

    expected_entities = list(item.get("expected_entities", []))
    entities_found = [e for e in expected_entities if _contains(pool, e)]
    entity_recall = (len(entities_found) / len(expected_entities)) if expected_entities else 1.0

    chains = item.get("expected_chains", [])
    if chains:
        chain_recall = max(_chain_coverage(chain, graph_paths) for chain in chains)
        chain_full = any(_chain_coverage(chain, graph_paths) >= 1.0 for chain in chains)
    else:
        chain_recall = None
        chain_full = None

    expected_terms = list(item.get("expected_answer_terms", []))
    answer_terms_found = [t for t in expected_terms if _contains(answer, t)]
    answer_term_recall = (len(answer_terms_found) / len(expected_terms)) if expected_terms else None

    stats = result.get("stats", {})
    return {
        "id": item["id"],
        "query": item["query"],
        "mode": mode,
        "citation_accuracy": stats.get("citation_accuracy", 0.0),
        "citation_validity": stats.get("citation_validity", 0.0),
        "total_claims": stats.get("total_claims", 0),
        "supported_claims": stats.get("supported_claims", 0),
        "unsupported_claims": stats.get("unsupported_claims", 0),
        "entity_recall": round(entity_recall, 4),
        "entities_missing": [e for e in expected_entities if e not in entities_found],
        "source_recall": round(source_recall, 4),
        "sources_missing": [s for s in expected_sources if s not in sources_found],
        "chain_recall": round(chain_recall, 4) if chain_recall is not None else None,
        "chain_full": chain_full,
        "answer_term_recall": round(answer_term_recall, 4) if answer_term_recall is not None else None,
        "retrieved_count": len(retrieved),
        "graph_path_count": len(graph_paths),
        "answer": answer,
        "graph_paths": [p.get("text") for p in graph_paths],
        "citations": [c.get("citation") for c in result.get("citations", [])],
    }


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    chain_rows = [r for r in rows if r["chain_recall"] is not None]
    term_rows = [r for r in rows if r["answer_term_recall"] is not None]
    return {
        "queries": len(rows),
        "citation_accuracy": _mean([r["citation_accuracy"] for r in rows]),
        "citation_validity": _mean([r["citation_validity"] for r in rows]),
        "queries_with_unsupported_claims": sum(1 for r in rows if r["unsupported_claims"] > 0),
        "total_claims": sum(r["total_claims"] for r in rows),
        "unsupported_claims": sum(r["unsupported_claims"] for r in rows),
        "entity_recall": _mean([r["entity_recall"] for r in rows]),
        "source_recall": _mean([r["source_recall"] for r in rows]),
        "multi_hop_recall": _mean([r["chain_recall"] for r in chain_rows]),
        "multi_hop_full_chain_rate": _mean([1.0 if r["chain_full"] else 0.0 for r in chain_rows]),
        "multi_hop_queries": len(chain_rows),
        "answer_term_recall": _mean([r["answer_term_recall"] for r in term_rows]),
        "answer_term_queries": len(term_rows),
    }


def build_engine(data_dir: Optional[str] = None, docs_dir: Optional[Path] = None, logs_dir: Optional[Path] = None) -> GraphRAGEngine:
    data_dir = data_dir or tempfile.mkdtemp(prefix="graphrag_eval_")
    engine = GraphRAGEngine(data_dir=data_dir)
    docs_dir = docs_dir or (ROOT / "sample_data" / "docs")
    logs_dir = logs_dir or (ROOT / "sample_data" / "logs")
    result = engine.ingest_paths([docs_dir, logs_dir])
    if result["skipped"]:
        raise RuntimeError(f"Evaluation corpus failed to ingest: {result['skipped']}")
    return engine


def run_evaluation(
    queries_path: Optional[Path] = None,
    data_dir: Optional[str] = None,
    top_k: int = 10,
    modes: Optional[list[str]] = None,
) -> dict[str, Any]:
    queries_path = queries_path or (ROOT / "eval" / "queries.json")
    items = json.loads(queries_path.read_text(encoding="utf-8"))
    modes = modes or list(MODES)
    engine = build_engine(data_dir=data_dir)

    results: dict[str, Any] = {"config": {"top_k": top_k, "queries": str(queries_path), "data_dir": engine.data_dir and str(engine.data_dir)}, "modes": {}}
    for mode in modes:
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; choose from {list(MODES)}")
        rows = [evaluate_query(engine, item, mode, top_k) for item in items]
        results["modes"][mode] = {"summary": summarize(rows), "queries": rows}
    return results


def print_report(results: dict[str, Any]) -> None:
    header = f"{'mode':<18}{'cit_acc':>8}{'cit_val':>8}{'unsupported':>12}{'entity_rec':>11}{'source_rec':>11}{'multihop_rec':>13}{'full_chain':>11}"
    print(header)
    print("-" * len(header))
    for mode, data in results["modes"].items():
        s = data["summary"]
        print(
            f"{mode:<18}{s['citation_accuracy']:>8.3f}{s['citation_validity']:>8.3f}"
            f"{s['queries_with_unsupported_claims']:>12d}{s['entity_recall']:>11.3f}"
            f"{s['source_recall']:>11.3f}{s['multi_hop_recall']:>13.3f}{s['multi_hop_full_chain_rate']:>11.3f}"
        )
    print()
    for mode, data in results["modes"].items():
        print(f"Mode: {mode}")
        for row in data["queries"]:
            chain = "-" if row["chain_recall"] is None else f"{row['chain_recall']:.2f}"
            print(
                f"  {row['id']:<24} cit={row['citation_accuracy']:.2f} entity={row['entity_recall']:.2f} "
                f"source={row['source_recall']:.2f} chain={chain}"
                + (f" missing={row['entities_missing']}" if row["entities_missing"] else "")
                + (f" src_missing={row['sources_missing']}" if row["sources_missing"] else "")
            )
        print()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Hybrid GraphRAG evaluation suite")
    parser.add_argument("--queries", default=str(ROOT / "eval" / "queries.json"))
    parser.add_argument("--data-dir", default=None, help="Index directory (default: a fresh temp directory)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--modes", nargs="*", default=None, choices=list(MODES))
    parser.add_argument("--json-out", default=None, help="Write full per-query results to this JSON file")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    results = run_evaluation(
        queries_path=Path(args.queries),
        data_dir=args.data_dir,
        top_k=args.top_k,
        modes=args.modes,
    )
    if not args.quiet:
        print_report(results)
    out = Path(args.json_out) if args.json_out else (ROOT / "eval" / "results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
