"""Overlap reranker behaviour and pluggable reranker selection."""
from __future__ import annotations

import pytest

from graphrag.models import Evidence
from graphrag.retrieval.query_parser import ParsedQuery
from graphrag.retrieval.reranker import (
    NoopReranker,
    OverlapReranker,
    Reranker,
    get_reranker,
)


def _ev(cid: str, text: str, score: float = 0.5) -> Evidence:
    return Evidence(
        chunk_id=cid,
        source_id="doc-a",
        title="Auth Service",
        kind="doc",
        text=text,
        line_start=1,
        line_end=3,
        page=None,
        section=None,
        score=score,
        rrf_score=score,
        ranks={"bm25": 1},
    )


PARSED = ParsedQuery(
    raw="redis timeout ERR_REDIS_OOM",
    error_codes=["ERR_REDIS_OOM"],
    services=["redis-cache"],
    keywords=["redis", "timeout", "err_redis_oom"],
)


def test_overlap_score_is_coverage_plus_weighted_entity_fraction() -> None:
    rr = OverlapReranker(alpha=0.05, entity_bonus=0.5)
    full = _ev("a", "redis timeout explained: ERR_REDIS_OOM")
    partial = _ev("b", "redis cache only, no error here")
    none = _ev("c", "completely unrelated onboarding prose")
    parsed = ParsedQuery(raw=PARSED.raw, error_codes=["ERR_REDIS_OOM"], keywords=["redis", "timeout"])

    s_full = rr.score(["redis", "timeout"], parsed, full)
    s_partial = rr.score(["redis", "timeout"], parsed, partial)
    s_none = rr.score(["redis", "timeout"], parsed, none)
    assert s_full == pytest.approx(1.0 + 0.5 * 1.0)  # 2/2 tokens + 1/1 entity
    assert s_partial == pytest.approx(0.5 + 0.5 * 0.0)  # 1/2 tokens, no entity
    assert s_none == pytest.approx(0.0)
    assert s_full > s_partial > s_none

    # entity bonus is configurable
    strong = OverlapReranker(entity_bonus=2.0)
    assert strong.score(["redis", "timeout"], parsed, full) == pytest.approx(1.0 + 2.0 * 1.0)
    # empty query tokens -> coverage 0; no parsed entities -> entity_fraction 0
    assert rr.score([], parsed, full) == pytest.approx(0.5)
    assert rr.score(["redis", "timeout"], None, full) == pytest.approx(1.0)


def test_rerank_orders_by_blended_score_and_preserves_inputs() -> None:
    rr = OverlapReranker(alpha=0.05)
    low_text_quality = _ev("a", "redis timeout ERR_REDIS_OOM", score=0.50)
    high_rrf_weak_text = _ev("b", "unrelated onboarding prose", score=0.52)
    mid = _ev("c", "redis cache", score=0.51)
    evidence = [high_rrf_weak_text, low_text_quality, mid]
    original_scores = [e.score for e in evidence]

    out = rr.rerank("redis timeout", evidence, PARSED)
    # inputs are not mutated (dataclasses.replace is used)
    assert [e.score for e in evidence] == original_scores
    assert all(e.metadata == {} for e in evidence)

    assert [e.chunk_id for e in out] == ["a", "c", "b"]
    scores = [e.score for e in out]
    assert scores == sorted(scores, reverse=True)
    for ev in out:
        assert ev.rerank_score >= 0
        assert ev.score == pytest.approx(ev.rrf_score + 0.05 * ev.rerank_score)
        assert ev.metadata["rrf_score"] == ev.rrf_score
    assert out[0].rerank_score > out[1].rerank_score > out[2].rerank_score == 0.0

    # parsed=None falls back to content tokens of the raw query and no entity bonus
    fallback = rr.rerank("redis timeout", evidence, None)
    assert fallback[0].chunk_id == "a"
    assert all(e.metadata["rrf_score"] == e.rrf_score for e in fallback)
    assert rr.rerank("redis timeout", [], PARSED) == []


def test_min_score_threshold_drops_weak_candidates_but_never_empties_output() -> None:
    rr = OverlapReranker(alpha=0.05, min_score=0.9)
    strong = _ev("strong", "redis timeout ERR_REDIS_OOM", score=0.5)
    weak = _ev("weak", "redis only", score=0.4)
    out = rr.rerank("redis timeout", [weak, strong], PARSED)
    assert [e.chunk_id for e in out] == ["strong"]

    # when nothing reaches the threshold the single best candidate is still returned
    rr_high = OverlapReranker(min_score=5.0)
    out_high = rr_high.rerank("redis timeout", [weak, strong], PARSED)
    assert len(out_high) == 1
    assert out_high[0].chunk_id == "strong"
    assert out_high[0].rerank_score == pytest.approx(1.25)

    # default min_score=0 keeps everything
    assert len(OverlapReranker().rerank("redis timeout", [weak, strong], PARSED)) == 2


def test_noop_reranker_and_factory() -> None:
    evidence = [_ev("a", "redis timeout", 0.5), _ev("b", "other", 0.4)]
    noop = NoopReranker()
    out = noop.rerank("redis timeout", evidence, PARSED)
    assert [e.chunk_id for e in out] == ["a", "b"]
    assert all(o.score == e.score and o.rerank_score == 0.0 for o, e in zip(out, evidence))
    assert out is not evidence  # new list, same immutable-by-convention items

    assert isinstance(get_reranker(), OverlapReranker)
    assert isinstance(get_reranker("overlap"), OverlapReranker)
    assert isinstance(get_reranker(None), NoopReranker)
    assert isinstance(get_reranker("noop"), NoopReranker)
    assert isinstance(get_reranker("none"), NoopReranker)
    custom = get_reranker("overlap", alpha=0.1, entity_bonus=1.0, min_score=0.2)
    assert custom.alpha == 0.1 and custom.entity_bonus == 1.0 and custom.min_score == 0.2
    assert isinstance(OverlapReranker(), Reranker)
    with pytest.raises(ValueError):
        get_reranker("cross-encoder")
