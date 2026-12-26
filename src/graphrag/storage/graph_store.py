"""NetworkX-backed knowledge graph with JSON persistence and provenance.

Nodes are services, error codes, APIs and document anchors; every edge carries
``source_id``, ``chunk_id`` and a line range so graph facts are verifiable.
"""
from __future__ import annotations

import json
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import networkx as nx

from ..models import GraphPath
from ..ingestion.entity_extract import KEYWORD_ERRORS, ExtractionResult


def _infer_type(node_id: str) -> str:
    if node_id.startswith("doc:"):
        return "Document"
    if node_id.startswith("ERR_") or node_id.startswith("HTTP_") or node_id in KEYWORD_ERRORS:
        return "ErrorCode"
    if re.match(r"^(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|ANY) /", node_id):
        return "API"
    return "Service"


def _edge_key(source: str, target: str, edge_type: str, source_id: str, chunk_id: str) -> str:
    return f"{source}|{edge_type}|{target}|{source_id}|{chunk_id}"


def _format_path(nodes: list[str], edges: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Render a traversal path left-to-right in its natural (causal) direction.

    If the path was discovered by walking edges backwards (first edge is
    ``reversed``), it is rendered in reverse so the text reads like
    ``ERR_REDIS_OOM -[TRIGGERS]-> ERR_TOKEN_TIMEOUT -[TRIGGERS]-> ERR_AUTH_503``.
    Returns ``(text, node_order)`` where ``node_order`` matches the text.
    """
    if not edges:
        return (nodes[0] if nodes else ""), list(nodes)
    if edges[0].get("reversed"):
        ordered = list(reversed(nodes))
        text = ordered[0]
        for edge in reversed(edges):
            if edge.get("reversed"):
                text += f" -[{edge['type']}]-> {edge['target']}"
            else:
                text += f" <-[{edge['type']}]- {edge['source']}"
        return text, ordered
    text = nodes[0]
    for edge in edges:
        if edge.get("reversed"):
            text += f" <-[{edge['type']}]- {edge['source']}"
        else:
            text += f" -[{edge['type']}]-> {edge['target']}"
    return text, list(nodes)


class GraphStore:
    """Directed multi-graph (parallel edges of different types are allowed)."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()

    # -- construction -------------------------------------------------------
    def add_node(self, node_id: str, node_type: Optional[str] = None, **attrs: Any) -> None:
        if self.graph.has_node(node_id):
            data = self.graph.nodes[node_id]
            data.update({k: v for k, v in attrs.items() if v is not None})
            if node_type:
                data["type"] = node_type
        else:
            self.graph.add_node(node_id, type=node_type or _infer_type(node_id), name=node_id, **attrs)

    def add_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        source_id: str,
        chunk_id: str,
        line_start: int,
        line_end: int,
        page: Optional[int] = None,
        evidence: str = "",
        weight: float = 1.0,
    ) -> str:
        if not self.graph.has_node(source):
            self.add_node(source)
        if not self.graph.has_node(target):
            self.add_node(target)
        key = _edge_key(source, target, edge_type, source_id, chunk_id)
        if self.graph.has_edge(source, target, key=key):
            data = self.graph.edges[source, target, key]
            data["weight"] = max(float(data.get("weight", 1.0)), float(weight))
            if evidence and len(evidence) > len(data.get("evidence", "")):
                data["evidence"] = evidence
            return key
        self.graph.add_edge(
            source,
            target,
            key=key,
            type=edge_type,
            source_id=source_id,
            chunk_id=chunk_id,
            line_start=int(line_start),
            line_end=int(line_end),
            page=page,
            evidence=evidence,
            weight=float(weight),
        )
        return key

    def add_extraction(self, extraction: ExtractionResult) -> int:
        for node_id, attrs in extraction.nodes.items():
            node_type = attrs.get("type")
            self.add_node(node_id, node_type=node_type, **{k: v for k, v in attrs.items() if k not in ("type", "name")})
        for e in extraction.edges:
            self.add_edge(
                e.source, e.target, e.type, e.source_id, e.chunk_id, e.line_start, e.line_end,
                page=e.page, evidence=e.evidence, weight=e.weight,
            )
        return len(extraction.edges)

    def remove_source(self, source_id: str) -> None:
        to_remove = [
            (u, v, k)
            for u, v, k, data in list(self.graph.edges(keys=True, data=True))
            if data.get("source_id") == source_id
        ]
        for u, v, k in to_remove:
            self.graph.remove_edge(u, v, key=k)
        doc_node = f"doc:{source_id}"
        if self.graph.has_node(doc_node):
            self.graph.remove_node(doc_node)
        isolated = [n for n, deg in list(self.graph.degree()) if deg == 0]
        for n in isolated:
            self.graph.remove_node(n)

    # -- lookups ------------------------------------------------------------
    @property
    def nodes(self) -> list[str]:
        return list(self.graph.nodes)

    def has_node(self, node_id: str) -> bool:
        return self.graph.has_node(node_id)

    def get_node(self, node_id: str) -> Optional[dict[str, Any]]:
        if not self.graph.has_node(node_id):
            return None
        return {"id": node_id, **dict(self.graph.nodes[node_id])}

    def find_nodes(self, term: str) -> list[str]:
        """Resolve a query term to graph node IDs (exact, case-insensitive, API path)."""
        term = (term or "").strip()
        if not term:
            return []
        if self.graph.has_node(term):
            return [term]
        lower = term.lower()
        exact = sorted(n for n in self.graph.nodes if str(n).lower() == lower)
        if exact:
            return exact
        # API path-only lookup ("/v1/auth/validate" or "ANY /v1/auth/validate" -> "POST /v1/auth/validate")
        if term.startswith("/") or term.upper().startswith("ANY /"):
            path = (term[4:] if term.upper().startswith("ANY /") else term).rstrip("/")
            return sorted(
                n for n in self.graph.nodes
                if isinstance(n, str) and re.match(r"^(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|ANY) ", n) and n.split(" ", 1)[1] == path
            )
        # "METHOD /path" query should also match an ANY /path node
        m = re.match(r"^(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+(/.*)$", term, re.IGNORECASE)
        if m:
            path = m.group(2).rstrip("/")
            return sorted(
                n for n in self.graph.nodes
                if isinstance(n, str) and n.startswith("ANY ") and n.split(" ", 1)[1] == path
            )
        return []

    def nodes_by_type(self, node_type: str) -> list[str]:
        return sorted(n for n, d in self.graph.nodes(data=True) if d.get("type") == node_type)

    # -- traversal ----------------------------------------------------------
    def _incident(self, node: str) -> list[tuple[str, str, str, str, dict[str, Any], bool]]:
        """Return traversable incident edges as (from, to, type, key, data, reversed).

        Document anchor nodes and DEFINED_IN edges are skipped: they record
        where an entity was mentioned, not how entities relate, and traversing
        them would create spurious paths through shared documents.
        """
        out: list[tuple[str, str, str, str, dict[str, Any], bool]] = []

        def _other_is_doc(other: str) -> bool:
            return self.graph.has_node(other) and self.graph.nodes[other].get("type") == "Document"

        for _u, v, k, data in self.graph.out_edges(node, keys=True, data=True):
            if data.get("type") == "DEFINED_IN" or _other_is_doc(v):
                continue
            out.append((node, v, data.get("type", "RELATED"), k, data, False))
        for u, _v, k, data in self.graph.in_edges(node, keys=True, data=True):
            if data.get("type") == "DEFINED_IN" or _other_is_doc(u):
                continue
            out.append((u, node, data.get("type", "RELATED"), k, data, True))
        # Causal/TRIGGERS edges first so failure cascades are never crowded out
        # by descriptive CALLS/EXPOSES edges when max_branch truncates.
        type_rank = {"TRIGGERS": 0, "CALLS": 1, "DEPENDS_ON": 1, "EXPOSES": 2}
        out.sort(
            key=lambda item: (
                type_rank.get(item[2], 3),
                -float(item[4].get("weight", 1.0)),
                item[1],
                item[2],
                item[3],
            )
        )
        return out

    def k_hop(
        self,
        seeds: Iterable[str],
        hops: int = 2,
        max_paths: int = 400,
        max_branch: int = 12,
    ) -> list[GraphPath]:
        """Breadth-first expansion up to ``hops`` edges from each seed.

        Traversal follows edges in both directions so that a query starting
        from a symptom (``ERR_CHECKOUT_500``) can still discover its root cause
        (``ERR_REDIS_OOM``). Each edge is stored with its original direction
        and a ``reversed`` flag; ``nodes`` are in traversal order.
        """
        seed_nodes: list[str] = []
        for seed in seeds:
            for node in self.find_nodes(seed):
                if node not in seed_nodes:
                    seed_nodes.append(node)

        paths: list[GraphPath] = []
        seen_nodes: set[tuple[str, ...]] = set()
        hops = max(0, int(hops))
        for seed in seed_nodes:
            queue: deque[tuple[str, list[str], list[dict[str, Any]]]] = deque()
            queue.append((seed, [seed], []))
            while queue and len(paths) < max_paths:
                node, node_path, edge_path = queue.popleft()
                if len(edge_path) >= hops:
                    continue
                branch = 0
                branch_seen: set[tuple[str, str]] = set()
                for src, dst, etype, key, data, reversed_edge in self._incident(node):
                    other = src if reversed_edge else dst
                    if other in node_path:
                        continue
                    # Collapse parallel edges (same neighbour + type from many
                    # chunks) so they don't crowd out other branches.
                    branch_sig = (other, etype)
                    if branch_sig in branch_seen:
                        continue
                    branch_seen.add(branch_sig)
                    branch += 1
                    if branch > max_branch:
                        break
                    edge_info = {
                        "source": src,
                        "target": dst,
                        "type": etype,
                        "source_id": data.get("source_id"),
                        "chunk_id": data.get("chunk_id"),
                        "line_start": data.get("line_start"),
                        "line_end": data.get("line_end"),
                        "page": data.get("page"),
                        "evidence": data.get("evidence", ""),
                        "weight": data.get("weight", 1.0),
                        "reversed": reversed_edge,
                    }
                    new_nodes = node_path + [other]
                    new_edges = edge_path + [edge_info]
                    node_sig = tuple(new_nodes)
                    if node_sig not in seen_nodes:
                        seen_nodes.add(node_sig)
                        text, ordered_nodes = _format_path(new_nodes, new_edges)
                        paths.append(
                            GraphPath(
                                nodes=ordered_nodes,
                                edges=new_edges,
                                hops=len(new_edges),
                                text=text,
                                seed=seed,
                            )
                        )
                    if len(new_edges) < hops:
                        queue.append((other, new_nodes, new_edges))
                    if len(paths) >= max_paths:
                        break
        return paths

    # -- export / persistence ----------------------------------------------
    def to_dict(self, node_type: Optional[str] = None) -> dict[str, Any]:
        nodes = []
        for n, data in self.graph.nodes(data=True):
            if node_type and data.get("type") != node_type:
                continue
            nodes.append({"id": n, **data})
        edges = []
        for u, v, k, data in self.graph.edges(keys=True, data=True):
            edges.append({"source": u, "target": v, "key": k, **data})
        return {"nodes": nodes, "edges": edges, "stats": self.stats()}

    def stats(self) -> dict[str, Any]:
        node_types = Counter(d.get("type", "Unknown") for _, d in self.graph.nodes(data=True))
        edge_types = Counter(d.get("type", "UNKNOWN") for _, _, d in self.graph.edges(data=True))
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "node_types": dict(sorted(node_types.items())),
            "edge_types": dict(sorted(edge_types.items())),
            "sources": sorted({d.get("source_id") for _, _, d in self.graph.edges(data=True) if d.get("source_id")}),
        }

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "nodes": [{"id": n, **data} for n, data in self.graph.nodes(data=True)],
            "edges": [
                {"source": u, "target": v, "key": k, **data}
                for u, v, k, data in self.graph.edges(keys=True, data=True)
            ],
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GraphStore":
        path = Path(path)
        store = cls()
        if not path.exists():
            return store
        payload = json.loads(path.read_text(encoding="utf-8"))
        for node in payload.get("nodes", []):
            data = dict(node)
            node_id = data.pop("id")
            store.graph.add_node(node_id, **data)
        for edge in payload.get("edges", []):
            data = dict(edge)
            u = data.pop("source")
            v = data.pop("target")
            k = data.pop("key")
            store.graph.add_edge(u, v, key=k, **data)
        return store
