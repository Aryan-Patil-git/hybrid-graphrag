"""Okapi BM25 index: identifier-aware tokenizer, exact scoring, persistence."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from graphrag.models import Chunk
from graphrag.storage.bm25_index import BM25Index
from graphrag.text_utils import content_tokens, is_identifier_token


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid, source_id=f"doc-{cid}", title="T", kind="doc", text=text, line_start=1, line_end=1
    )


DOCS = [
    _chunk("redis", "redis-cache ran out of memory with ERR_REDIS_OOM and token lookups became slow"),
    _chunk("auth", "auth-service returns ERR_AUTH_503 when token-service times out and reports ERR_TOKEN_TIMEOUT"),
    _chunk("gateway", "gateway exposes POST /v1/checkout and forwards requests to checkout-service"),
]


def test_identifier_aware_tokenizer_keeps_whole_identifiers_and_parts() -> None:
    tokens = content_tokens("ERR_AUTH_503 causes ERR_TOKEN_TIMEOUT for auth-service")
    assert "err_auth_503" in tokens
    assert {"err", "auth", "503"}.issubset(tokens)
    assert "err_token_timeout" in tokens
    assert "auth-service" in tokens and "auth" in tokens and "service" in tokens
    # stopwords are dropped, content words survive
    assert "for" not in tokens and "causes" in tokens
    # CamelCase is split before lowercasing
    assert "service" in content_tokens("ServiceA calls ServiceB")
    assert is_identifier_token("err_auth_503")
    assert is_identifier_token("auth-service")
    assert is_identifier_token("503")
    assert not is_identifier_token("timeout")


def test_exact_entity_search_ranks_matching_chunk_first() -> None:
    idx = BM25Index()
    idx.add(DOCS)
    assert len(idx) == 3
    hits = idx.search("ERR_AUTH_503", top_k=3)
    assert hits and hits[0][0] == "auth" and hits[0][1] > 0
    # the identifier-aware tokenizer also emits parts, so a chunk sharing the
    # `err` part may score weakly, but never outranks the exact match
    assert "gateway" not in [cid for cid, _ in hits]
    assert all(cid in {"auth", "redis"} for cid, _ in hits)

    hits = idx.search("redis-cache ERR_REDIS_OOM", top_k=3)
    assert hits[0][0] == "redis"
    assert "gateway" not in [cid for cid, _ in hits]

    # identifier boost: exact error-code query outranks a chunk that only shares parts
    partial = BM25Index()
    partial.add([
        _chunk("exact", "ERR_AUTH_503 is returned by auth-service"),
        _chunk("partial", "the auth flow validates a 503 response code for users"),
    ])
    ranked = [cid for cid, _ in partial.search("ERR_AUTH_503", top_k=2)]
    assert ranked == ["exact", "partial"]
    assert partial.query_weights("ERR_AUTH_503")["err_auth_503"] == pytest.approx(partial.identifier_boost)
    assert partial.query_weights("timeout")["timeout"] == pytest.approx(1.0)


def test_bm25_score_matches_documented_formula_exactly() -> None:
    idx = BM25Index(k1=1.5, b=0.75, identifier_boost=2.0)
    idx.add(DOCS)
    query = "ERR_AUTH_503 token timeout"
    weights = idx.query_weights(query)

    def reference(cid: str) -> float:
        tokens = content_tokens(next(c.text for c in DOCS if c.chunk_id == cid))
        tf_map: dict[str, int] = {}
        for t in tokens:
            tf_map[t] = tf_map.get(t, 0) + 1
        dl = len(tokens)
        n = len(idx)
        avgdl = sum(len(content_tokens(c.text)) for c in DOCS) / n
        total = 0.0
        for term, qw in weights.items():
            tf = tf_map.get(term, 0)
            df = sum(1 for c in DOCS if term in content_tokens(c.text))
            if tf == 0 or df == 0:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            total += qw * idf * tf * (1.5 + 1.0) / (tf + 1.5 * (1.0 - 0.75 + 0.75 * dl / avgdl))
        return total

    hits = dict(idx.search(query, top_k=10))
    assert hits["auth"] == pytest.approx(reference("auth"))
    assert hits["redis"] == pytest.approx(reference("redis"))
    assert idx.avgdl == pytest.approx(sum(len(content_tokens(c.text)) for c in DOCS) / 3)

    ranked = [cid for cid, _ in idx.search(query, top_k=10)]
    assert ranked[0] == "auth"  # contains all three query terms
    scores = [score for _cid, score in idx.search(query, top_k=10)]
    assert scores == sorted(scores, reverse=True)


def test_query_terms_are_deduplicated_and_boost_terms_add_weight() -> None:
    idx = BM25Index()
    idx.add(DOCS)
    once = idx.search("timeout", top_k=5)
    twice = idx.search("timeout timeout timeout", top_k=5)
    assert once == twice  # query weights use max per term, never sum duplicates
    assert [cid for cid, _ in once] == ["auth"]

    # boosting with an unrelated identifier must not change a chunk that shares
    # none of the boosted tokens
    plain = dict(idx.search("checkout", top_k=5))
    boosted = dict(idx.search("checkout", top_k=5, boost_terms=["ERR_REDIS_OOM"]))
    assert set(plain) == {"gateway"}
    assert boosted["gateway"] == pytest.approx(plain["gateway"])

    # boosting pulls in entities relevant to the boost term and lifts their score
    plain_mem = dict(idx.search("memory", top_k=5))
    boosted_mem = dict(idx.search("memory", top_k=5, boost_terms=["ERR_REDIS_OOM"]))
    assert set(plain_mem) == {"redis"}
    assert boosted_mem["redis"] > plain_mem["redis"]
    assert boosted_mem["auth"] > 0  # shares the `err` token part with ERR_REDIS_OOM
    assert "gateway" not in boosted_mem

    # boost terms with multiple tokens add weight per unknown token (idf-gated)
    plain_timeout = dict(idx.search("timeout", top_k=5))
    boosted_timeout = dict(idx.search("timeout", top_k=5, boost_terms=["ERR_REDIS_OOM"]))
    assert boosted_timeout["auth"] > plain_timeout["auth"] > 0
    assert boosted_timeout["redis"] > 0 and "redis" not in plain_timeout


def test_add_remove_and_rebuild_keep_postings_consistent() -> None:
    idx = BM25Index()
    idx.add(DOCS)
    idx.add([DOCS[0]])  # duplicate add replaces, never double-counts
    assert len(idx) == 3
    assert idx.df["err_redis_oom"] == 1

    idx.remove(["redis"])
    assert len(idx) == 2 and "redis" not in idx.doc_ids
    assert idx.search("OOM") == []  # "oom" existed only in the removed chunk
    assert [cid for cid, _ in idx.search("ERR_REDIS_OOM")] == ["auth"]  # only via the shared `err` part
    assert idx.df.get("err_redis_oom") is None
    assert idx.search("ERR_AUTH_503")[0][0] == "auth"

    idx.remove(["does-not-exist"])
    assert len(idx) == 2

    idx.rebuild(DOCS)
    assert len(idx) == 3
    assert idx.search("ERR_REDIS_OOM")[0][0] == "redis"
    idx.clear()
    assert len(idx) == 0 and idx.search("timeout") == [] and idx.avgdl == 0.0


def test_save_load_roundtrip_preserves_scores_and_parameters(tmp_path: Path) -> None:
    idx = BM25Index(k1=1.2, b=0.6, identifier_boost=3.0)
    idx.add(DOCS)
    path = tmp_path / "bm25.json"
    idx.save(path)

    loaded = BM25Index.load(path)
    assert (loaded.k1, loaded.b, loaded.identifier_boost) == (1.2, 0.6, 3.0)
    assert loaded.doc_ids == idx.doc_ids
    assert len(loaded) == len(idx)
    loaded_results = loaded.search("ERR_AUTH_503 token timeout", top_k=5)
    orig_results = idx.search("ERR_AUTH_503 token timeout", top_k=5)
    assert [doc_id for doc_id, _ in loaded_results] == [doc_id for doc_id, _ in orig_results]
    assert [score for _, score in loaded_results] == pytest.approx([score for _, score in orig_results])
    # missing file yields an empty, usable index
    empty = BM25Index.load(tmp_path / "missing.json")
    assert len(empty) == 0 and empty.search("timeout") == []
