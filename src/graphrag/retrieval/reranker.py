"""Optional lightweight reranker (no model downloads).

``OverlapReranker`` blends the fused RRF score with query-term coverage and
exact-entity presence, and can drop weak candidates below ``min_score``.
``NoopReranker`` disables reranking entirely.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any, Optional

from ..models import Evidence
from ..retrieval.query_parser import ParsedQuery
from ..text_utils import content_tokens


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, evidence: list[Evidence], parsed: Optional[ParsedQuery]) -> list[Evidence]: ...


class NoopReranker(Reranker):
    def rerank(self, query: str, evidence: list[Evidence], parsed: Optional[ParsedQuery] = None) -> list[Evidence]:
        return list(evidence)


class OverlapReranker(Reranker):
    """Score-threshold + lexical-overlap reranker.

    ``rerank_score = coverage + entity_bonus * entity_fraction`` where coverage
    is the fraction of query content tokens present in the candidate text and
    entity_fraction is the share of parsed exact entities present. The final
    score is ``rrf_score + alpha * rerank_score`` so the reranker refines the
    fusion ranking without discarding multi-channel consensus.
    """

    def __init__(self, alpha: float = 0.05, min_score: float = 0.0, entity_bonus: float = 0.5) -> None:
        self.alpha = float(alpha)
        self.min_score = float(min_score)
        self.entity_bonus = float(entity_bonus)

    def score(self, query_tokens: list[str], parsed: Optional[ParsedQuery], evidence: Evidence) -> float:
        q = set(query_tokens)
        ev_tokens = set(content_tokens(evidence.text))
        coverage = (len(q & ev_tokens) / len(q)) if q else 0.0
        entities = parsed.entities if parsed else []
        text_low = evidence.text.lower()
        entity_hits = sum(1 for e in entities if e.lower() in text_low)
        entity_fraction = (entity_hits / len(entities)) if entities else 0.0
        return float(coverage + self.entity_bonus * entity_fraction)

    def rerank(self, query: str, evidence: list[Evidence], parsed: Optional[ParsedQuery] = None) -> list[Evidence]:
        if not evidence:
            return []
        q_tokens = list(parsed.keywords) if parsed and parsed.keywords else content_tokens(query)
        scored: list[tuple[Evidence, float]] = []
        for ev in evidence:
            s = self.score(q_tokens, parsed, ev)
            scored.append((ev, s))
        if self.min_score > 0:
            kept = [(ev, s) for ev, s in scored if s >= self.min_score]
            if kept:
                scored = kept
            else:
                scored = [max(scored, key=lambda item: (item[1], -item[0].rrf_score, item[0].chunk_id))]
        out: list[Evidence] = []
        for ev, s in scored:
            out.append(
                replace(
                    ev,
                    rerank_score=float(s),
                    score=float(ev.score + self.alpha * s),
                    metadata={**ev.metadata, "rrf_score": ev.rrf_score},
                )
            )
        out.sort(key=lambda e: (-e.score, -e.rerank_score, e.chunk_id))
        return out


def get_reranker(name: Optional[str] = "overlap", **kwargs: Any) -> Reranker:
    if name in (None, "none", "noop", "off"):
        return NoopReranker()
    if name in ("overlap", "default"):
        return OverlapReranker(**kwargs)
    raise ValueError(f"Unknown reranker {name!r}; use 'overlap' or 'none'")
