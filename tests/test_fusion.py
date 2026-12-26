"""RRF fusion, query parsing and the end-to-end hybrid retriever pipeline."""
from __future__ import annotations

import pytest

from graphrag.engine import GraphRAGEngine
from graphrag.retrieval.hybrid_fusion import (
    HybridRetriever,
    detect_query_intent,
    is_causal_query,
    rrf_fuse,
)
from graphrag.retrieval.query_parser import ParsedQuery, parse_query

DOCS = {
    "doc-redis-cache": """# Redis Cache

redis-cache stores session tokens in memory.
redis-cache returns ERR_REDIS_OOM when its memory limit is exceeded.
""",
    "doc-token-service": """# Token Service

token-service depends on redis-cache for token lookups.
token-service returns ERR_TOKEN_TIMEOUT when redis-cache does not respond within 2000 ms.
ERR_REDIS_OOM causes ERR_TOKEN_TIMEOUT in token-service.
""",
    "doc-auth-service": """# Auth Service

auth-service calls token-service to validate tokens.
auth-service returns ERR_AUTH_503 when token-service times out.
ERR_TOKEN_TIMEOUT causes ERR_AUTH_503 in auth-service.
""",
}

CAUSAL_QUERY = "Why does auth-service return ERR_AUTH_503 when redis-cache runs out of memory?"


@pytest.fixture()
def mini_engine() -> GraphRAGEngine:
    engine = GraphRAGEngine(data_dir=None)
    for source_id, text in DOCS.items():
        res = engine.ingest_text(text, source_id=source_id, title=text.splitlines()[0].lstrip("# "))
        assert res["ingested"] and not res["skipped"]
    return engine


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------


def test_rrf_fuse_matches_exact_formula_one_over_k_plus_rank() -> None:
    fused = rrf_fuse({"bm25": ["a", "b"], "vector": ["b", "c"]}, k=60)
    assert fused["a"]["score"] == pytest.approx(1 / 61)
    assert fused["a"]["ranks"] == {"bm25": 1}
    assert fused["b"]["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["b"]["ranks"] == {"bm25": 2, "vector": 1}
    assert fused["c"]["score"] == pytest.approx(1 / 62)
    assert fused["c"]["ranks"] == {"vector": 2}
    # a document ranked by both channels always beats a single-channel document
    assert fused["b"]["score"] > fused["a"]["score"] > fused["c"]["score"]

    # (doc_id, score) tuples and lists are accepted; the channel score is ignored
    tuples = rrf_fuse({"bm25": [("a", 12.5), ("b", 3.0)]}, k=60)
    assert tuples == {"a": {"score": pytest.approx(1 / 61), "ranks": {"bm25": 1}},
                      "b": {"score": pytest.approx(1 / 62), "ranks": {"bm25": 2}}}

    # duplicates inside one channel only count once (rank advances without gaps)
    deduped = rrf_fuse({"bm25": ["a", "a", ("a", 1.0), "b"]}, k=10)
    assert deduped["a"] == {"score": pytest.approx(1 / 11), "ranks": {"bm25": 1}}
    assert deduped["b"] == {"score": pytest.approx(1 / 12), "ranks": {"bm25": 2}}

    # k=0 is allowed: 1/rank
    assert rrf_fuse({"bm25": ["a", "b"]}, k=0)["b"]["score"] == pytest.approx(0.5)
    assert rrf_fuse({}, k=60) == {}
    assert rrf_fuse({"bm25": []}) == {}
    with pytest.raises(ValueError):
        rrf_fuse({"bm25": ["a"]}, k=-1)


def test_rrf_fuse_order_is_independent_of_channel_iteration() -> None:
    channels = {"bm25": ["a", "b", "c"], "vector": ["c", "b", "d"], "graph": ["b", "d"]}
    forward = rrf_fuse(channels, k=60)
    reverse = rrf_fuse(dict(reversed(list(channels.items()))), k=60)
    assert forward == reverse
    # b: 1/62 + 1/62 + 1/61 is the strongest consensus document
    assert max(forward, key=lambda d: forward[d]["score"]) == "b"
    assert forward["b"]["ranks"] == {"bm25": 2, "vector": 2, "graph": 1}


# ---------------------------------------------------------------------------
# Query parsing and intent
# ---------------------------------------------------------------------------


def test_parse_query_extracts_exact_entities_and_keywords() -> None:
    parsed = parse_query(CAUSAL_QUERY)
    assert parsed.error_codes == ["ERR_AUTH_503"]
    assert parsed.services == ["auth-service", "redis-cache"]
    assert parsed.entities == ["ERR_AUTH_503", "auth-service", "redis-cache"]
    assert {"err_auth_503", "auth-service", "redis-cache", "memory"}.issubset(set(parsed.keywords))
    assert "why" not in parsed.keywords and "when" not in parsed.keywords  # stopwords dropped
    as_dict = parsed.to_dict()
    assert as_dict["entities"] == parsed.entities and as_dict["raw"] == CAUSAL_QUERY


def test_parse_query_resolves_aliases_known_apis_and_http_codes() -> None:
    known_services = ["auth-service", "checkout-service", "redis-cache", "gateway"]
    known_apis = ["POST /v1/checkout", "GET /v1/health"]

    # bare alias "auth" resolves to the known service auth-service (>= 4 chars)
    alias = parse_query("How does auth fail?", known_services=known_services)
    assert alias.services == ["auth-service"]
    assert parse_query("How does api fail?", known_services=known_services).services == []

    api = parse_query("Which endpoint does gateway expose at POST /v1/checkout?", known_services=known_services, known_apis=known_apis)
    assert "POST /v1/checkout" in api.apis and "gateway" in api.services
    bare_api = parse_query("What does /v1/checkout do?", known_services=known_services, known_apis=known_apis)
    assert "ANY /v1/checkout" in bare_api.apis or "POST /v1/checkout" in bare_api.apis

    # HTTP status codes: bare 4xx/5xx and "HTTP 503"; units/times are not codes
    assert parse_query("What does 503 mean?").error_codes == ["HTTP_503"]
    assert parse_query("Why did the client get HTTP 429?").error_codes == ["HTTP_429"]
    units = parse_query("2000 ms timeout, 503 ms latency, 429 requests, 3 retries")
    assert units.error_codes == []
    assert parse_query("What does 2026-03-14T10:02:11Z show?").error_codes == []
    assert parse_query("ERR_REDIS_OOM and TIMEOUT").error_codes == ["ERR_REDIS_OOM", "TIMEOUT"]


def test_query_intent_classification_drives_path_scoring() -> None:
    failure = parse_query(CAUSAL_QUERY)
    assert detect_query_intent(CAUSAL_QUERY, failure) == "failure"
    assert detect_query_intent("Why did the request fail?", parse_query("Why did the request fail?")) == "failure"
    assert detect_query_intent("The service crashed during an outage", parse_query("The service crashed during an outage")) == "failure"

    dep_q = "What is the dependency chain from gateway to redis-cache?"
    assert is_causal_query(dep_q)
    assert detect_query_intent(dep_q, parse_query(dep_q)) == "dependency"

    general_q = "What does the gateway expose?"
    assert detect_query_intent(general_q, parse_query(general_q)) == "general"
    assert detect_query_intent("Describe the onboarding overview", parse_query("Describe the onboarding overview")) == "general"
    assert isinstance(parse_query(CAUSAL_QUERY), ParsedQuery)


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------


def _assert_rrf_scores(result) -> None:
    k = result.config["rrf_k"]
    assert result.evidence
    for ev in result.evidence:
        assert ev.rrf_score == pytest.approx(sum(1.0 / (k + r) for r in ev.ranks.values()))
        assert ev.score == pytest.approx(ev.rrf_score)


def test_bm25_only_channel_has_exact_rrf_scores_and_no_graph(mini_engine: GraphRAGEngine) -> None:
    r = mini_engine.retriever.retrieve(CAUSAL_QUERY, top_k=5, channels=("bm25",), use_reranker=False)
    assert r.config["channels"] == ["bm25"]
    assert set(r.channel_rankings) == {"bm25"}
    assert r.graph_paths == [] and r.seeds == []
    assert r.evidence and all(not ev.added_for_path for ev in r.evidence)
    assert all(set(ev.ranks) == {"bm25"} for ev in r.evidence)
    _assert_rrf_scores(r)
    # BM25 top-ranked chunk also has the best fused score, and top_k is honoured
    top_bm25 = r.channel_rankings["bm25"][0]["chunk_id"]
    assert r.evidence[0].chunk_id == top_bm25
    assert len(r.evidence) == len(DOCS)
    assert len(mini_engine.retriever.retrieve(CAUSAL_QUERY, top_k=2, channels=("bm25",), use_reranker=False).evidence) == 2
    # provenance is carried through for every evidence item
    for ev in r.evidence:
        assert ev.source_id.startswith("doc-") and ev.kind == "doc"
        assert 1 <= ev.line_start <= ev.line_end
        assert ev.text


def test_vector_only_channel_uses_cosine_ranking(mini_engine: GraphRAGEngine) -> None:
    r = mini_engine.retriever.retrieve(
        "memory limit exceeded tokens", top_k=3, channels=("vector",), use_reranker=False
    )
    assert r.config["channels"] == ["vector"]
    assert set(r.channel_rankings) == {"vector"}
    assert r.graph_paths == []
    assert r.evidence[0].source_id == "doc-redis-cache"
    _assert_rrf_scores(r)
    assert all(set(ev.ranks) == {"vector"} for ev in r.evidence)
    # query with no content tokens yields no evidence
    empty = mini_engine.retriever.retrieve("the and of", channels=("vector",), use_reranker=False)
    assert empty.evidence == []


def test_hybrid_without_graph_fuses_two_channels_with_rrf(mini_engine: GraphRAGEngine) -> None:
    r = mini_engine.retriever.retrieve(
        "token timeout redis memory", top_k=10, channels=("bm25", "vector"), use_reranker=False
    )
    assert r.config["channels"] == ["bm25", "vector"]
    assert set(r.channel_rankings) == {"bm25", "vector"}
    assert r.graph_paths == []
    _assert_rrf_scores(r)
    # at least one chunk is retrieved by both channels -> its RRF score is the sum of two terms
    consensus = [ev for ev in r.evidence if len(ev.ranks) == 2]
    assert consensus, [(ev.chunk_id, ev.ranks) for ev in r.evidence]
    for ev in consensus:
        k = r.config["rrf_k"]
        assert ev.rrf_score == pytest.approx(
            1.0 / (k + ev.ranks["bm25"]) + 1.0 / (k + ev.ranks["vector"])
        )
    # evidence order is descending fused score
    scores = [ev.score for ev in r.evidence]
    assert scores == sorted(scores, reverse=True)


def test_full_hybrid_adds_graph_channel_and_multi_hop_paths(mini_engine: GraphRAGEngine) -> None:
    r = mini_engine.retriever.retrieve(CAUSAL_QUERY, top_k=10, use_reranker=False)
    assert r.config["channels"] == ["bm25", "vector", "graph"]
    assert set(r.channel_rankings) == {"bm25", "vector", "graph"}
    assert r.seeds and set(r.seeds) >= {"ERR_AUTH_503", "auth-service", "redis-cache"}
    assert r.graph_paths
    path_texts = [p["text"] for p in r.graph_paths]
    assert any("ERR_REDIS_OOM -[TRIGGERS]-> ERR_TOKEN_TIMEOUT -[TRIGGERS]-> ERR_AUTH_503" in t for t in path_texts), path_texts
    # the causal chain is ranked above descriptive CALLS paths for a failure question
    multi = [p for p in r.graph_paths if p["hops"] >= 2]
    assert multi and r.graph_paths[0]["hops"] >= 2
    assert any("TRIGGERS" in r.graph_paths[0]["text"] for _ in [0])
    # every graph path edge carries provenance
    for p in r.graph_paths:
        for e in p["edges"]:
            assert e["chunk_id"] and e["source_id"] and e["line_start"]
            assert e["type"] in {"CALLS", "DEPENDS_ON", "TRIGGERS", "EXPOSES"}
    _assert_rrf_scores(r)  # reranker off -> scores are pure RRF
    assert any("graph" in ev.ranks for ev in r.evidence)


def test_graph_channel_alone_returns_paths_and_seeded_chunks(mini_engine: GraphRAGEngine) -> None:
    r = mini_engine.retriever.retrieve(CAUSAL_QUERY, top_k=10, channels=("graph",), use_reranker=False)
    assert set(r.channel_rankings) == {"graph"}
    assert r.graph_paths
    assert r.evidence
    _assert_rrf_scores(r)
    assert all(set(ev.ranks) == {"graph"} for ev in r.evidence)
    # ranked graph evidence only comes from chunks the graph channel ranked
    ranked_ids = {ev.chunk_id for ev in r.evidence if not ev.added_for_path}
    assert ranked_ids == {item["chunk_id"] for item in r.channel_rankings["graph"]}
    for ev in r.evidence:
        if ev.added_for_path:
            assert ev.score == 0.0 and ev.ranks == {}


def test_retriever_guarantees_path_evidence_even_with_small_top_k(mini_engine: GraphRAGEngine) -> None:
    r = mini_engine.retriever.retrieve(CAUSAL_QUERY, top_k=1, channels=("graph",), use_reranker=False)
    ranked = [ev for ev in r.evidence if not ev.added_for_path]
    extra = [ev for ev in r.evidence if ev.added_for_path]
    assert len(ranked) == 1
    assert extra, "multi-hop path chunks should be pulled into context for a causal question"
    for ev in extra:
        assert ev.score == 0.0 and ev.rrf_score == 0.0 and ev.rerank_score == 0.0
        assert ev.ranks == {} and ev.metadata.get("added_for_path") is True
        assert ev.line_start <= ev.line_end and ev.text
    # all chunks backing the top multi-hop path are present in the evidence pool
    top_multi = next(p for p in r.graph_paths if p["hops"] >= 2)
    present = {ev.chunk_id for ev in r.evidence}
    assert {e["chunk_id"] for e in top_multi["edges"]} <= present
    assert len(extra) <= 6

    # disabling the graph guarantee removes the extra chunks
    retriever = HybridRetriever(
        chunks=mini_engine.chunks,
        bm25=mini_engine.bm25,
        vector_store=mini_engine.vectors,
        graph_store=mini_engine.graph,
        ensure_graph_paths=False,
    )
    r2 = retriever.retrieve(CAUSAL_QUERY, top_k=1, channels=("graph",), use_reranker=False)
    assert all(not ev.added_for_path for ev in r2.evidence)
    assert len([ev for ev in r2.evidence if not ev.added_for_path]) == 1


def test_hops_override_and_unknown_channels(mini_engine: GraphRAGEngine) -> None:
    r1 = mini_engine.retriever.retrieve(CAUSAL_QUERY, hops=1, channels=("graph",), use_reranker=False)
    assert r1.config["graph_hops"] == 1
    assert r1.graph_paths and {p["hops"] for p in r1.graph_paths} == {1}
    # one-hop traversal from a node includes incoming edges (original direction kept)
    assert any("TRIGGERS" in p["text"] for p in r1.graph_paths)

    r2 = mini_engine.retriever.retrieve(CAUSAL_QUERY, hops=2, channels=("graph",), use_reranker=False)
    assert r2.config["graph_hops"] == 2
    assert any(p["hops"] == 2 for p in r2.graph_paths)
    assert all(p["hops"] <= 2 for p in r2.graph_paths)

    # unknown channel names are ignored; no active channel = no evidence
    bogus = mini_engine.retriever.retrieve(CAUSAL_QUERY, channels=("nope",), use_reranker=False)
    assert bogus.config["channels"] == [] and bogus.evidence == [] and bogus.graph_paths == []
    # empty index behaves the same way
    empty = GraphRAGEngine(data_dir=None)
    res = empty.query("Why does auth-service return ERR_AUTH_503?")
    assert res["mode"] == "no-evidence" and res["retrieved"] == [] and res["answer"].startswith("No supporting evidence")
    assert res["stats"]["citation_accuracy"] == 1.0 and res["citations"] == []


def test_reranker_changes_scores_only_when_enabled(mini_engine: GraphRAGEngine) -> None:
    off = mini_engine.query(CAUSAL_QUERY, top_k=6, use_reranker=False)
    on = mini_engine.query(CAUSAL_QUERY, top_k=6, use_reranker=True)
    assert off["retrieval_config"]["use_reranker"] is False
    assert on["retrieval_config"]["use_reranker"] is True
    assert all(ev["rerank_score"] == 0.0 for ev in off["retrieved"])
    assert any(ev["rerank_score"] > 0.0 for ev in on["retrieved"])
    for ev in on["retrieved"]:
        assert ev["score"] == pytest.approx(ev["rrf_score"] + 0.05 * ev["rerank_score"], abs=1e-4)
    assert [ev["score"] for ev in on["retrieved"]] == sorted([ev["score"] for ev in on["retrieved"]], reverse=True)
    # both produce citable answers on the same corpus
    assert on["stats"]["citation_accuracy"] == 1.0 and off["stats"]["citation_accuracy"] == 1.0
