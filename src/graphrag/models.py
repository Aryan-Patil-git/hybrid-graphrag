"""Shared data models for the Hybrid GraphRAG engine.

Everything here is plain dataclasses with ``to_dict`` helpers so that the
storage layer can persist to JSON/JSONL without any custom serializers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    """Drop private/None-heavy keys when serialising for API responses."""
    return {k: v for k, v in d.items() if not k.startswith("_")}


@dataclass
class Chunk:
    """A retrievable unit of text with strict provenance metadata."""

    chunk_id: str
    source_id: str
    title: str
    kind: str  # "doc" | "log"
    text: str
    line_start: int
    line_end: int
    page: Optional[int] = None
    section: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def citation(self, line_start: Optional[int] = None, line_end: Optional[int] = None) -> str:
        """Return a verifiable citation token for this chunk (or a sub-range)."""
        if self.page is not None:
            return f"[{self.source_id}:p{self.page}]"
        ls = self.line_start if line_start is None else line_start
        le = self.line_end if line_end is None else line_end
        return f"[{self.source_id}:L{ls}-L{le}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "title": self.title,
            "kind": self.kind,
            "text": self.text,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "page": self.page,
            "section": self.section,
            "metadata": self.metadata,
            "citation": self.citation(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=d["chunk_id"],
            source_id=d["source_id"],
            title=d.get("title", d["source_id"]),
            kind=d.get("kind", "doc"),
            text=d["text"],
            line_start=int(d.get("line_start", 1)),
            line_end=int(d.get("line_end", d.get("line_start", 1))),
            page=d.get("page"),
            section=d.get("section"),
            metadata=dict(d.get("metadata") or {}),
        )


@dataclass
class Citation:
    """A verified citation resolved against a retrieved chunk."""

    source_id: str
    chunk_id: str
    title: str
    kind: str
    locator: str
    line_start: int
    line_end: int
    page: Optional[int]
    citation: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "chunk_id": self.chunk_id,
            "title": self.title,
            "kind": self.kind,
            "locator": self.locator,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "page": self.page,
            "citation": self.citation,
            "text": self.text,
        }


@dataclass
class Evidence:
    """A ranked piece of evidence returned by the hybrid retriever."""

    chunk_id: str
    source_id: str
    title: str
    kind: str
    text: str
    line_start: int
    line_end: int
    page: Optional[int]
    section: Optional[str]
    score: float
    rrf_score: float
    ranks: dict[str, int] = field(default_factory=dict)
    rerank_score: float = 0.0
    graph_paths: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    added_for_path: bool = False

    def citation(self, line_start: Optional[int] = None, line_end: Optional[int] = None) -> str:
        if self.page is not None:
            return f"[{self.source_id}:p{self.page}]"
        ls = self.line_start if line_start is None else line_start
        le = self.line_end if line_end is None else line_end
        return f"[{self.source_id}:L{ls}-L{le}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "title": self.title,
            "kind": self.kind,
            "text": self.text,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "page": self.page,
            "section": self.section,
            "score": round(float(self.score), 6),
            "rrf_score": round(float(self.rrf_score), 6),
            "ranks": dict(self.ranks),
            "rerank_score": round(float(self.rerank_score), 6),
            "graph_paths": self.graph_paths,
            "metadata": self.metadata,
            "added_for_path": self.added_for_path,
            "citation": self.citation(),
        }


@dataclass
class GraphPath:
    """A k-hop traversal path. ``nodes`` are in traversal order; ``edges`` keep
    their original direction plus a ``reversed`` flag when traversed backwards."""

    nodes: list[str]
    edges: list[dict[str, Any]]
    hops: int
    text: str
    seed: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": self.edges,
            "hops": self.hops,
            "text": self.text,
            "seed": self.seed,
        }


@dataclass
class RetrievalResult:
    query: str
    parsed: dict[str, Any]
    evidence: list[Evidence]
    graph_paths: list[dict[str, Any]]
    seeds: list[str]
    channel_rankings: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_rankings: bool = False) -> dict[str, Any]:
        out = {
            "query": self.query,
            "parsed": self.parsed,
            "seeds": self.seeds,
            "evidence": [e.to_dict() for e in self.evidence],
            "graph_paths": self.graph_paths,
            "config": self.config,
        }
        if include_rankings:
            out["channel_rankings"] = self.channel_rankings
        return out
