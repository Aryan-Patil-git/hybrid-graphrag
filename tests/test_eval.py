"""Evaluation suite tests: metric math, mode isolation and quality thresholds."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

import evaluate as ev
from graphrag.engine import GraphRAGEngine

ROOT = Path(__file__).resolve().parent.parent
QUERIES_PATH = ROOT / "eval" / "queries.json"


@pytest.fixture(scope="session")
def evaluation() -> dict[str, Any]:
    """Run the full evaluation once for the whole test session."""
    return ev.run_evaluation(queries_path=QUERIES_PATH, top_k=10)


# ---------------------------------------------------------------------------
# Metric unit tests
# ---------------------------------------------------------------------------


def test_chain_coverage_counts_only_original_direction_edges() -> None:
    chain = ["ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", "ERR_AUTH_503"]
    assert ev._chain_coverage(chain, []) == 0.0
    e1 = {"source": "ERR_REDIS_OOM", "target": "ERR_TOKEN_TIMEOUT"}
    e2 = {"source": "ERR_TOKEN_TIMEOUT", "target": "ERR_AUTH_503"}
    assert ev._chain_coverage(chain, [{"edges": [e1]}]) == 0.5
    assert ev._chain_coverage(chain, [{"edges": [e2]}]) == 0.5
    # edges may be spread across multiple returned paths
    assert ev._chain_coverage(chain, [{"edges": [e1]}, {"edges": [e2]}]) == 1.0
    assert ev._chain_coverage(chain, [{"edges": [e1, e2]}]) == 1.0
    # the reversed edge (or traversal flag) does not count as coverage
    assert ev._chain_coverage(chain, [{"edges": [{"source": "ERR_TOKEN_TIMEOUT", "target": "ERR_REDIS_OOM"}]}]) == 0.0
    assert ev._chain_coverage(chain, [{"edges": [{**e1, "reversed": True}, e2]}]) == 1.0
    # matching is case-insensitive; single-node chains are trivially covered
    assert ev._chain_coverage(["a", "b"], [{"edges": [{"source": "A", "target": "B"}]}]) == 1.0
    assert ev._chain_coverage(["solo"], []) == 1.0


def test_summarize_averages_over_queries_and_only_relevant_rows() -> None:
    rows = [
        {
            "citation_accuracy": 1.0, "citation_validity": 1.0, "unsupported_claims": 0, "total_claims": 4,
            "entity_recall": 1.0, "source_recall": 1.0, "chain_recall": 1.0, "chain_full": True,
            "answer_term_recall": 0.5,
        },
        {
            "citation_accuracy": 0.5, "citation_validity": 0.5, "unsupported_claims": 2, "total_claims": 4,
            "entity_recall": 0.5, "source_recall": 0.5, "chain_recall": 0.0, "chain_full": False,
            "answer_term_recall": 1.0,
        },
        {
            "citation_accuracy": 1.0, "citation_validity": 1.0, "unsupported_claims": 0, "total_claims": 2,
            "entity_recall": 1.0, "source_recall": 1.0, "chain_recall": None, "chain_full": None,
            "answer_term_recall": None,
        },
    ]
    summary = ev.summarize(rows)
    assert summary == {
        "queries": 3,
        "citation_accuracy": 0.8333,
        "citation_validity": 0.8333,
        "queries_with_unsupported_claims": 1,
        "total_claims": 10,
        "unsupported_claims": 2,
        "entity_recall": 0.8333,
        "source_recall": 0.8333,
        "multi_hop_recall": 0.5,
        "multi_hop_full_chain_rate": 0.5,
        "multi_hop_queries": 2,
        "answer_term_recall": 0.75,
        "answer_term_queries": 2,
    }
    assert ev.summarize([])["queries"] == 0
    assert ev._mean([]) == 0.0 and ev._mean([1.0, 0.5]) == 0.75


def test_queries_file_and_modes_are_well_formed() -> None:
    items = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    assert len(items) == 12
    assert len({item["id"] for item in items}) == 12
    assert list(ev.MODES) == ["bm25", "vector", "hybrid-no-graph", "full"]
    assert ev.MODES["full"]["channels"] == ["bm25", "vector", "graph"]
    assert ev.MODES["bm25"]["channels"] == ["bm25"] and ev.MODES["vector"]["channels"] == ["vector"]
    assert ev.MODES["hybrid-no-graph"]["channels"] == ["bm25", "vector"]
    assert ev.MODES["full"]["use_reranker"] is True and ev.MODES["bm25"]["use_reranker"] is False
    chain_items = [i for i in items if i.get("expected_chains")]
    assert len(chain_items) == 11
    for item in items:
        assert item["id"] and item["query"]
        assert item["expected_entities"] and item["expected_sources"]
        for chain in item.get("expected_chains", []):
            assert len(chain) >= 2 and all(isinstance(n, str) and n for n in chain)
    assert {i["id"] for i in items} >= {"cascade-checkout", "cascade-redis-auth", "http-503", "payment-cascade", "dependency-chain"}


# ---------------------------------------------------------------------------
# End-to-end evaluation behaviour and thresholds
# ---------------------------------------------------------------------------


def test_evaluation_runs_all_modes_and_isolates_graph_evidence(evaluation: dict[str, Any]) -> None:
    assert evaluation["config"]["top_k"] == 10
    modes = evaluation["modes"]
    assert list(modes) == ["bm25", "vector", "hybrid-no-graph", "full"]
    for mode in ("bm25", "vector", "hybrid-no-graph"):
        rows = modes[mode]["queries"]
        assert len(rows) == 12
        assert modes[mode]["summary"]["queries"] == 12
        # graph channels disabled -> no graph paths and zero multi-hop recall
        assert all(row["graph_path_count"] == 0 for row in rows), mode
        assert all(row["graph_paths"] == [] for row in rows), mode
        assert modes[mode]["summary"]["multi_hop_recall"] == 0.0
        assert modes[mode]["summary"]["multi_hop_full_chain_rate"] == 0.0
        assert all(row["chain_recall"] == 0.0 for row in rows if row["chain_recall"] is not None)

    full_rows = modes["full"]["queries"]
    assert len(full_rows) == 12
    assert modes["full"]["summary"]["multi_hop_queries"] == 11
    chain_rows = [row for row in full_rows if row["chain_recall"] is not None]
    assert len(chain_rows) == 11 and all(row["graph_path_count"] > 0 for row in chain_rows)
    http_row = next(row for row in full_rows if row["id"] == "http-503")
    assert http_row["chain_recall"] is None and http_row["chain_full"] is None
    assert "Service Unavailable" in http_row["answer"] and "[doc-rfc-9110-http-semantics:" in http_row["answer"]
    # every query row exposes the evidence needed to recompute the metrics
    required = {
        "id", "query", "mode", "citation_accuracy", "citation_validity", "total_claims",
        "supported_claims", "unsupported_claims", "entity_recall", "entities_missing",
        "source_recall", "sources_missing", "chain_recall", "chain_full", "answer_term_recall",
        "retrieved_count", "graph_path_count", "answer", "graph_paths", "citations",
    }
    for row in full_rows:
        assert required <= set(row)
        assert row["mode"] == "full" and row["total_claims"] > 0
        assert row["retrieved_count"] > 0 and row["answer"]
        assert row["citations"] and all(c.startswith("[") and c.endswith("]") for c in row["citations"])


def test_baselines_have_perfect_citation_scores_but_zero_multi_hop_recall(evaluation: dict[str, Any]) -> None:
    for mode in ("bm25", "vector", "hybrid-no-graph"):
        summary = evaluation["modes"][mode]["summary"]
        assert summary["citation_accuracy"] >= 0.95, mode
        assert summary["citation_validity"] >= 0.95, mode
        assert summary["queries_with_unsupported_claims"] == 0 and summary["unsupported_claims"] == 0, mode
        assert summary["multi_hop_recall"] == 0.0, mode
        assert summary["multi_hop_full_chain_rate"] == 0.0, mode
    # the multilingual/noisy log queries are hardest for plain lexical retrieval
    bm25_rows = {row["id"]: row for row in evaluation["modes"]["bm25"]["queries"]}
    assert "HTTP_503" in bm25_rows["http-503"]["entities_missing"]


def test_full_hybrid_meets_quality_thresholds_and_beats_baselines(evaluation: dict[str, Any]) -> None:
    full = evaluation["modes"]["full"]["summary"]
    baselines = [evaluation["modes"][m]["summary"] for m in ("bm25", "vector", "hybrid-no-graph")]

    # Acceptance thresholds for the full pipeline on the synthetic corpus.
    assert full["citation_accuracy"] >= 0.95
    assert full["citation_validity"] >= 0.95
    assert full["queries_with_unsupported_claims"] == 0
    assert full["unsupported_claims"] == 0
    assert full["entity_recall"] >= 0.80
    assert full["source_recall"] >= 0.80
    assert full["multi_hop_recall"] >= 0.80
    assert full["multi_hop_full_chain_rate"] >= 0.80
    assert full["answer_term_recall"] >= 0.80

    # The graph channel is what unlocks multi-hop recall.
    assert full["multi_hop_recall"] > max(b["multi_hop_recall"] for b in baselines)
    assert full["multi_hop_full_chain_rate"] > max(b["multi_hop_full_chain_rate"] for b in baselines)
    assert all(full["entity_recall"] >= b["entity_recall"] for b in baselines)
    assert all(full["source_recall"] >= b["source_recall"] for b in baselines)
    assert full["queries"] == 12 and full["multi_hop_queries"] == 11 and full["answer_term_queries"] == 2
    assert full["multi_hop_recall"] == 1.0 and full["multi_hop_full_chain_rate"] == 1.0
    assert full["entity_recall"] == 1.0 and full["source_recall"] == 1.0
    assert full["citation_accuracy"] == 1.0 and full["citation_validity"] == 1.0


def test_every_full_mode_chain_query_recovers_its_expected_chain(evaluation: dict[str, Any]) -> None:
    items = {item["id"]: item for item in json.loads(QUERIES_PATH.read_text(encoding="utf-8"))}
    rows = {row["id"]: row for row in evaluation["modes"]["full"]["queries"]}
    for qid, item in items.items():
        row = rows[qid]
        assert row["entities_missing"] == [], qid
        assert row["sources_missing"] == [], qid
        assert row["citation_accuracy"] == 1.0 and row["unsupported_claims"] == 0, qid
        if not item.get("expected_chains"):
            assert row["chain_recall"] is None
            continue
        assert row["chain_recall"] == 1.0 and row["chain_full"] is True, qid
        # the rendered top paths show each expected edge in its original direction:
        # either forward ``a -[TYPE]-> b`` or reverse ``b <-[TYPE]- a``
        chain = item["expected_chains"][0]
        joined = " ".join(row["graph_paths"])
        for a, b in zip(chain, chain[1:]):
            forward = re.search(re.escape(a) + r" -\[[A-Z_]+\]-> " + re.escape(b), joined)
            reverse = re.search(re.escape(b) + r" <-\[[A-Z_]+\]- " + re.escape(a), joined)
            assert forward or reverse, (qid, a, b, joined)


def test_evaluate_query_metrics_on_a_small_in_memory_engine() -> None:
    engine = GraphRAGEngine(data_dir=None)
    engine.ingest_text(
        "# Redis Cache\n\nredis-cache returns ERR_REDIS_OOM when memory is exhausted.\n", source_id="doc-redis-cache"
    )
    engine.ingest_text(
        "# Token Service\n\ntoken-service depends on redis-cache for token lookups.\n"
        "ERR_REDIS_OOM causes ERR_TOKEN_TIMEOUT in token-service.\n",
        source_id="doc-token-service",
    )
    engine.ingest_text(
        "# Auth Service\n\nauth-service calls token-service to validate tokens.\n"
        "ERR_TOKEN_TIMEOUT causes ERR_AUTH_503 in auth-service.\n",
        source_id="doc-auth-service",
    )
    item = {
        "id": "unit-cascade",
        "query": "Why does auth-service return ERR_AUTH_503 when redis-cache runs out of memory?",
        "expected_entities": ["auth-service", "ERR_AUTH_503", "ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT"],
        "expected_sources": ["doc-redis-cache", "doc-token-service", "doc-auth-service"],
        "expected_chains": [["ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", "ERR_AUTH_503"]],
        "expected_answer_terms": ["ERR_AUTH_503"],
    }

    full = ev.evaluate_query(engine, item, "full", top_k=10)
    assert full["mode"] == "full" and full["id"] == "unit-cascade" and full["query"] == item["query"]
    assert full["chain_recall"] == 1.0 and full["chain_full"] is True
    assert full["entities_missing"] == [] and full["entity_recall"] == 1.0
    assert full["sources_missing"] == [] and full["source_recall"] == 1.0
    assert full["citation_accuracy"] == 1.0 and full["citation_validity"] == 1.0
    assert full["unsupported_claims"] == 0 and full["total_claims"] == full["supported_claims"] > 0
    assert full["answer_term_recall"] == 1.0 and "ERR_AUTH_503" in full["answer"]
    assert full["graph_path_count"] > 0 and full["retrieved_count"] > 0
    assert any("ERR_REDIS_OOM -[TRIGGERS]-> ERR_TOKEN_TIMEOUT" in p for p in full["graph_paths"])
    assert "[doc-redis-cache:" in full["answer"] or "[doc-token-service:" in full["answer"]

    lexical = ev.evaluate_query(engine, item, "bm25", top_k=10)
    assert lexical["graph_path_count"] == 0 and lexical["chain_recall"] == 0.0 and lexical["chain_full"] is False
    assert lexical["citation_accuracy"] == 1.0

    # partial coverage is reported honestly
    item2 = dict(
        item,
        expected_entities=["auth-service", "ERR_AUTH_503", "NOT_A_REAL_ENTITY"],
        expected_sources=["doc-redis-cache", "doc-missing"],
        expected_chains=[["ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", "ERR_NOT_REAL"]],
    )
    partial = ev.evaluate_query(engine, item2, "full", top_k=10)
    assert partial["chain_recall"] == 0.5 and partial["chain_full"] is False
    assert partial["entities_missing"] == ["NOT_A_REAL_ENTITY"]
    assert partial["entity_recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert partial["sources_missing"] == ["doc-missing"]
    assert partial["source_recall"] == 0.5


def test_evaluate_cli_writes_json_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    items = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    subset = [item for item in items if item["id"] in {"cascade-checkout", "http-503"}]
    queries_file = tmp_path / "subset.json"
    queries_file.write_text(json.dumps(subset), encoding="utf-8")
    out_file = tmp_path / "results.json"

    rc = ev.main([
        "--queries", str(queries_file),
        "--modes", "hybrid-no-graph", "full",
        "--top-k", "8",
        "--quiet",
        "--json-out", str(out_file),
    ])
    assert rc == 0
    assert out_file.exists()
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["config"]["top_k"] == 8
    assert list(payload["modes"]) == ["hybrid-no-graph", "full"]
    for mode in ("hybrid-no-graph", "full"):
        assert payload["modes"][mode]["summary"]["queries"] == 2
        assert [row["id"] for row in payload["modes"][mode]["queries"]] == ["cascade-checkout", "http-503"]
    assert payload["modes"]["full"]["summary"]["multi_hop_recall"] == 1.0
    assert payload["modes"]["hybrid-no-graph"]["summary"]["multi_hop_recall"] == 0.0
    assert "Results written to" in capsys.readouterr().out

    # non-quiet mode prints the summary table for each mode
    rc = ev.main(["--queries", str(queries_file), "--modes", "full", "--json-out", str(tmp_path / "r2.json")])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "mode" in printed and "full" in printed and "multihop_rec" in printed
    with pytest.raises(ValueError):
        ev.run_evaluation(queries_path=queries_file, modes=["unknown-mode"], top_k=5)
