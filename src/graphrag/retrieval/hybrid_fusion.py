"""Hybrid retrieval: BM25 + dense vectors + graph k-hop expansion fused with RRF.

    RRF(d) = sum over channels r of 1 / (k + rank_r(d))    (ranks are 1-based)

The public entry point is :meth:`HybridRetriever.retrieve`, which returns ranked
evidence with full provenance plus the graph paths that were traversed.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ..models import Chunk, Evidence, GraphPath, RetrievalResult
from ..text_utils import node_matches_entity
from ..storage.bm25_index import BM25Index
from ..storage.graph_store import GraphStore
from ..storage.vector_store import VectorStore
from .query_parser import ParsedQuery, parse_query, resolve_graph_seeds
from .reranker import NoopReranker, OverlapReranker, Reranker

RankingInput = Sequence[Union[str, Tuple[str, float], List[Any]]]

_CAUSAL_QUERY_RE = re.compile(
    r"\b(?:why|how|cause[sd]?|causing|cascade[sd]?|trigger(?:s|ed)?|lead(?:s)?|led|result(?:s|ed)?|"
    r"affect(?:s|ed)?|impact(?:s|ed)?|propagat(?:e|es|ed)|root\s+cause|fail(?:s|ed|ure)?|outage|"
    r"depend(?:s|ency|encies)?|path|chain|downstream|upstream)\b",
    re.IGNORECASE,
)


_ERROR_TERMS_RE = re.compile(
    r"\b(?:errors?|fail(?:s|ed|ing|ure|ures)?|unavailable|timeouts?|timed?\s+out|"
    r"out[- ]of[- ]memory|oom|crash(?:es|ed|ing)?|outage|incident|cascade[sd]?|"
    r"exception|corrupt(?:ion|ed)?)\b",
    re.IGNORECASE,
)
_DEPENDENCY_TERMS_RE = re.compile(
    r"\b(?:depend(?:s|ency|encies)?|calls?|calling|routes?|topology|architecture|"
    r"chain\s+from|path\s+from|upstream|downstream|exposes?)\b",
    re.IGNORECASE,
)


def is_causal_query(query: str) -> bool:
    return bool(_CAUSAL_QUERY_RE.search(query or ""))


def detect_query_intent(query: str, parsed: Any) -> str:
    """Classify the question so path ranking favours the right edge types.

    ``failure``    error / outage questions -> causal TRIGGERS cascades
    ``dependency`` architecture questions with no error terms -> CALLS / DEPENDS_ON
    ``general``    everything else (e.g. definitional questions)
    """
    error_codes = parsed.get("error_codes", []) if isinstance(parsed, dict) else getattr(parsed, "error_codes", [])
    if error_codes or _ERROR_TERMS_RE.search(query or ""):
        return "failure"
    if is_causal_query(query) and _DEPENDENCY_TERMS_RE.search(query or ""):
        return "dependency"
    return "general"


def rrf_fuse(rankings: Dict[str, RankingInput], k: int = 60) -> Dict[str, Dict[str, Any]]:
    """Reciprocal Rank Fusion with the exact formula ``sum 1 / (k + rank)``.

    ``rankings`` maps a channel name to a best-first list of document IDs (or
    ``(doc_id, score)`` tuples; the score is ignored for fusion). Ranks start
    at 1. A document appearing twice in one channel's list is counted once.
    Returns ``{doc_id: {"score": float, "ranks": {channel: rank}}}``.
    """
    if k < 0:
        raise ValueError("RRF constant k must be >= 0")
    fused: Dict[str, Dict[str, Any]] = {}
    for channel, items in rankings.items():
        seen: set[str] = set()
        rank = 0
        for item in items:
            doc_id = item[0] if isinstance(item, (tuple, list)) else str(item)
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rank += 1
            entry = fused.setdefault(doc_id, {"score": 0.0, "ranks": {}})
            entry["score"] += 1.0 / (k + rank)
            entry["ranks"][channel] = rank
    return fused


class HybridRetriever:
    """Single ``retrieve(query)`` interface over the three retrieval channels."""

    def __init__(
        self,
        chunks: Dict[str, Chunk],
        bm25: BM25Index,
        vector_store: VectorStore,
        graph_store: GraphStore,
        reranker: Optional[Reranker] = None,
        rrf_k: int = 60,
        channel_top_k: int = 20,
        graph_hops: int = 3,
        use_reranker: bool = True,
        ensure_graph_paths: bool = True,
        max_paths_in_result: int = 12,
    ) -> None:
        self.chunks = chunks  # shared reference: engine mutates the same dict
        self.bm25 = bm25
        self.vector_store = vector_store
        self.graph = graph_store
        self.reranker: Reranker = reranker or OverlapReranker()
        self.rrf_k = int(rrf_k)
        self.channel_top_k = int(channel_top_k)
        self.graph_hops = int(graph_hops)
        self.use_reranker = bool(use_reranker)
        self.ensure_graph_paths = bool(ensure_graph_paths)
        self.max_paths_in_result = int(max_paths_in_result)

    # -- graph helpers ------------------------------------------------------
    def _rank_chunks_from_paths(self, paths: List[GraphPath]) -> List[Tuple[str, float]]:
        info: Dict[str, Dict[str, float]] = {}
        for path in paths:
            for depth, edge in enumerate(path.edges, start=1):
                cid = edge.get("chunk_id")
                if not cid or cid not in self.chunks:
                    continue
                rec = info.setdefault(cid, {"depth": float(depth), "weight": 0.0, "count": 0.0})
                rec["depth"] = min(rec["depth"], float(depth))
                rec["weight"] = max(rec["weight"], float(edge.get("weight", 1.0)))
                rec["count"] += 1.0
        ordered = sorted(info.items(), key=lambda kv: (kv[1]["depth"], -kv[1]["weight"], -kv[1]["count"], kv[0]))
        total = len(ordered) or 1
        # rank-based graph score (only ordering matters for RRF)
        return [(cid, 1.0 - idx / total) for idx, (cid, _rec) in enumerate(ordered)]

    def _entity_hits(self, path: GraphPath, parsed: ParsedQuery) -> int:
        return sum(1 for entity in parsed.entities if any(node_matches_entity(n, entity) for n in path.nodes))

    def _score_path(
        self,
        path: GraphPath,
        parsed: ParsedQuery,
        selected_ids: set[str],
        intent: str = "general",
    ) -> float:
        entity_hits = self._entity_hits(path, parsed)
        weight = sum(float(e.get("weight", 1.0)) for e in path.edges)
        missing = sum(1 for e in path.edges if e.get("chunk_id") not in selected_ids)
        # Prefer coherent paths: consistent edge orientation along the traversal
        reversed_count = sum(1 for e in path.edges if e.get("reversed"))
        consistent = 1 if reversed_count in (0, len(path.edges)) else 0
        n_edges = len(path.edges) or 1
        trigger_edges = sum(1 for e in path.edges if e.get("type") == "TRIGGERS")
        service_edges = sum(1 for e in path.edges if e.get("type") in ("CALLS", "DEPENDS_ON"))
        trigger_ratio = trigger_edges / n_edges
        service_ratio = service_edges / n_edges
        bonus = 0.75 * consistent
        if intent == "failure":
            # A question about error codes wants failure cascades, not the
            # (also true, but less useful) service topology between the anchors.
            bonus += 4.0 * trigger_ratio - 1.5 * service_edges
            if not consistent and n_edges >= 3:
                # Long paths that zig-zag (forward, backward, forward) through a
                # hub error stitch unrelated failures together.
                bonus -= 4.0 * (n_edges - 2)
        elif intent == "dependency":
            # A question about dependencies without any error anchor wants
            # CALLS / DEPENDS_ON paths rather than error chains.
            bonus += 2.0 * service_ratio
        return 2.0 * entity_hits + 1.0 * path.hops + 0.2 * weight + bonus - 0.3 * missing

    def _intent(self, query: str, parsed: ParsedQuery) -> str:
        return detect_query_intent(query, parsed)

    def _ranked_paths(
        self,
        paths: List[GraphPath],
        parsed: ParsedQuery,
        selected_ids: Optional[set[str]] = None,
        intent: str = "general",
    ) -> List[Tuple[float, GraphPath]]:
        sel = selected_ids or set()
        scored = [(self._score_path(p, parsed, sel, intent), p) for p in paths]
        scored.sort(key=lambda item: (-item[0], -item[1].hops, item[1].text))
        # Different seeds often discover the same rendered chain; keep the
        # best-scoring copy so it doesn't occupy multiple context slots.
        unique: List[Tuple[float, GraphPath]] = []
        seen_text: set[str] = set()
        for score, path in scored:
            if path.text in seen_text:
                continue
            seen_text.add(path.text)
            unique.append((score, path))
        return unique

    # -- main entry point ---------------------------------------------------
    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        hops: Optional[int] = None,
        use_reranker: Optional[bool] = None,
        channels: Sequence[str] = ("bm25", "vector", "graph"),
    ) -> RetrievalResult:
        """Run the hybrid pipeline and return evidence + graph paths + provenance."""
        top_k = max(1, int(top_k))
        hops_used = self.graph_hops if hops is None else int(hops)
        active = [c for c in channels if c in ("bm25", "vector", "graph")]
        rerank_on = self.use_reranker if use_reranker is None else bool(use_reranker)

        known_services = self.graph.nodes_by_type("Service")
        known_apis = self.graph.nodes_by_type("API")
        parsed = parse_query(query, known_services=known_services, known_apis=known_apis)
        boost_terms = parsed.entities

        rankings: Dict[str, List[Tuple[str, float]]] = {}
        seeds: List[str] = []
        paths: List[GraphPath] = []

        if "bm25" in active:
            rankings["bm25"] = [
                (cid, s) for cid, s in self.bm25.search(query, top_k=self.channel_top_k, boost_terms=boost_terms)
                if cid in self.chunks
            ]
        if "vector" in active:
            rankings["vector"] = [
                (cid, s) for cid, s in self.vector_store.search(query, top_k=self.channel_top_k)
                if cid in self.chunks
            ]
        if "graph" in active:
            seeds = resolve_graph_seeds(parsed, self.graph)
            paths = self.graph.k_hop(seeds, hops=hops_used) if seeds else []
            rankings["graph"] = self._rank_chunks_from_paths(paths)

        fused = rrf_fuse({ch: lst for ch, lst in rankings.items()}, k=self.rrf_k)

        # paths sorted by relevance to this query (for output and evidence linking)
        intent = self._intent(query, parsed)
        ranked_paths = self._ranked_paths(paths, parsed, intent=intent)
        path_dicts = [p.to_dict() for _, p in ranked_paths]

        evidence: List[Evidence] = []
        for cid, info in fused.items():
            chunk = self.chunks.get(cid)
            if chunk is None:
                continue
            linked = [pd for pd in path_dicts if any(e.get("chunk_id") == cid for e in pd["edges"])][:3]
            evidence.append(
                Evidence(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    title=chunk.title,
                    kind=chunk.kind,
                    text=chunk.text,
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    page=chunk.page,
                    section=chunk.section,
                    score=float(info["score"]),
                    rrf_score=float(info["score"]),
                    ranks=dict(info["ranks"]),
                    graph_paths=linked,
                    metadata=dict(chunk.metadata),
                )
            )
        evidence.sort(key=lambda e: (-e.score, e.chunk_id))

        if rerank_on and self.reranker is not None and not isinstance(self.reranker, NoopReranker):
            evidence = self.reranker.rerank(query, evidence, parsed)
        selected = evidence[:top_k]

        # Graph-aware guarantee: make sure the chunks of the most relevant
        # multi-hop paths are present in the context so the cascade is citable.
        if self.ensure_graph_paths and "graph" in active and ranked_paths:
            selected_ids = {e.chunk_id for e in selected}
            cover = self._ranked_paths(paths, parsed, selected_ids, intent=intent)
            multi_hop = [(s, p) for s, p in cover if p.hops >= 2]
            causal = is_causal_query(query)
            extra = 0
            added_paths = 0
            for _score, path in multi_hop:
                if added_paths >= 3:
                    break
                if self._entity_hits(path, parsed) < 2 and not causal:
                    continue  # don't drag graph context into definitional questions
                added_paths += 1
                for edge in path.edges:
                    cid = edge.get("chunk_id")
                    if not cid or cid in selected_ids or cid not in self.chunks or extra >= 6:
                        continue
                    chunk = self.chunks[cid]
                    linked = [pd for pd in path_dicts if any(e.get("chunk_id") == cid for e in pd["edges"])][:3]
                    selected.append(
                        Evidence(
                            chunk_id=chunk.chunk_id,
                            source_id=chunk.source_id,
                            title=chunk.title,
                            kind=chunk.kind,
                            text=chunk.text,
                            line_start=chunk.line_start,
                            line_end=chunk.line_end,
                            page=chunk.page,
                            section=chunk.section,
                            score=0.0,
                            rrf_score=0.0,
                            ranks={},
                            rerank_score=0.0,
                            graph_paths=linked,
                            metadata={**chunk.metadata, "added_for_path": True},
                            added_for_path=True,
                        )
                    )
                    selected_ids.add(cid)
                    extra += 1

        channel_rankings: Dict[str, List[Dict[str, Any]]] = {}
        for ch, lst in rankings.items():
            channel_rankings[ch] = [
                {
                    "rank": i + 1,
                    "chunk_id": cid,
                    "score": round(float(score), 6),
                    "source_id": self.chunks[cid].source_id if cid in self.chunks else None,
                }
                for i, (cid, score) in enumerate(lst)
            ]

        config = {
            "rrf_k": self.rrf_k,
            "channel_top_k": self.channel_top_k,
            "graph_hops": hops_used,
            "channels": active,
            "use_reranker": rerank_on,
            "reranker": type(self.reranker).__name__,
            "ensure_graph_paths": self.ensure_graph_paths,
            "query_intent": intent,
            "top_k": top_k,
        }
        return RetrievalResult(
            query=query,
            parsed=parsed.to_dict(),
            evidence=selected,
            graph_paths=path_dicts[: self.max_paths_in_result],
            seeds=seeds,
            channel_rankings=channel_rankings,
            config=config,
        )

    retrieve_evidence = retrieve  # alias for readability in some call sites
