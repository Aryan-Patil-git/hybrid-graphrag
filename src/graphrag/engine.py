"""GraphRAGEngine: orchestrates ingestion, indexing, persistence and querying."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

from .embeddings import Embedder, get_embedder
from .generation.cite_enforcer import CiteEnforcer
from .generation.composer import AnswerGenerator
from .ingestion.entity_extract import (
    SERVICE_SUFFIXES,
    _CAMEL_SERVICE_RE,
    _GENERIC_SERVICE_NAMES,
    extract_chunk,
)
from .ingestion.log_parser import parse_log_text
from .ingestion.pdf_parser import (
    PdfDependencyMissing,
    parse_file,
    parse_markdown_or_text,
)
from .models import Chunk
from .retrieval.hybrid_fusion import HybridRetriever
from .retrieval.reranker import OverlapReranker, Reranker
from .storage.bm25_index import BM25Index
from .storage.graph_store import GraphStore
from .storage.vector_store import VectorStore
from .text_utils import is_log_text, sanitize_source_id, slugify, truncate, unique_preserve

_STANDALONE_SERVICES = frozenset({"gateway", "postgres", "kafka", "nginx", "envoy", "vault", "consul"})
_SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".text", ".log", ".pdf"}


def _service_from_name(name: str) -> Optional[str]:
    if not name:
        return None
    low = name.lower()
    if low in _STANDALONE_SERVICES:
        return low
    if "-" in low:
        suffix = low.rsplit("-", 1)[-1]
        if suffix in SERVICE_SUFFIXES and low not in _GENERIC_SERVICE_NAMES:
            return low
    if _CAMEL_SERVICE_RE.fullmatch(name):
        return name
    return None


def _derive_default_service(chunk: Chunk) -> Optional[str]:
    """Infer the owning service of a document from its source ID or title."""
    sid = chunk.source_id
    for prefix in ("doc-", "log-"):
        if sid.startswith(prefix):
            svc = _service_from_name(sid[len(prefix):])
            if svc:
                return svc
    return _service_from_name(chunk.title or "")


class GraphRAGEngine:
    """End-to-end engine with optional on-disk persistence under ``data_dir``."""

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        embedder: Union[str, Embedder] = "hashing",
        rrf_k: int = 60,
        channel_top_k: int = 20,
        graph_hops: int = 3,
        use_reranker: bool = True,
        reranker: Optional[Reranker] = None,
        generator: Optional[AnswerGenerator] = None,
        auto_load: bool = True,
    ) -> None:
        self.data_dir: Optional[Path] = Path(data_dir) if data_dir is not None else None
        self.embedder: Embedder = get_embedder(embedder)
        self.chunks: dict[str, Chunk] = {}
        self.sources: dict[str, dict[str, Any]] = {}
        self.bm25 = BM25Index()
        self.vectors = VectorStore(self.embedder)
        self.graph = GraphStore()
        self.retriever = HybridRetriever(
            chunks=self.chunks,
            bm25=self.bm25,
            vector_store=self.vectors,
            graph_store=self.graph,
            reranker=reranker or OverlapReranker(),
            rrf_k=rrf_k,
            channel_top_k=channel_top_k,
            graph_hops=graph_hops,
            use_reranker=use_reranker,
        )
        self.generator: AnswerGenerator = generator or AnswerGenerator.from_env()
        if auto_load and self.data_dir is not None:
            self.load()

    # ------------------------------------------------------------------ ingest
    def _rebuild_indexes(self) -> None:
        chunks = list(self.chunks.values())
        self.bm25.rebuild(chunks)
        self.vectors.rebuild(chunks)

    def remove_source(self, source_id: str) -> None:
        old_ids = [cid for cid, c in self.chunks.items() if c.source_id == source_id]
        for cid in old_ids:
            del self.chunks[cid]
        self.graph.remove_source(source_id)
        self.sources.pop(source_id, None)

    def ingest_chunks(self, chunks: Sequence[Chunk], default_service: Optional[str] = None) -> dict[str, Any]:
        """Add chunks (replacing any previous version of the same sources)."""
        if not chunks:
            return {"ingested": [], "skipped": [], "total_chunks": 0, "stats": self.stats()}
        source_ids = unique_preserve(c.source_id for c in chunks)
        for sid in source_ids:
            self.remove_source(sid)

        edges_per_source: dict[str, int] = {sid: 0 for sid in source_ids}
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk
            ds = default_service
            if ds is None and chunk.kind == "doc":
                ds = _derive_default_service(chunk)
            extraction = extract_chunk(chunk, default_service=ds)
            self.graph.add_extraction(extraction)
            edges_per_source[chunk.source_id] = edges_per_source.get(chunk.source_id, 0) + len(extraction.edges)

        self._rebuild_indexes()

        ingested: list[dict[str, Any]] = []
        for sid in source_ids:
            src_chunks = [c for c in chunks if c.source_id == sid]
            first = src_chunks[0]
            self.sources[sid] = {
                "source_id": sid,
                "title": first.title,
                "kind": first.kind,
                "chunks": len(src_chunks),
                "format": first.metadata.get("format"),
            }
            ingested.append(
                {
                    "source_id": sid,
                    "title": first.title,
                    "kind": first.kind,
                    "chunks": len(src_chunks),
                    "edges_extracted": edges_per_source.get(sid, 0),
                }
            )
        self.save()
        return {"ingested": ingested, "skipped": [], "total_chunks": len(chunks), "stats": self.stats()}

    def ingest_text(
        self,
        text: str,
        source_id: Optional[str] = None,
        title: Optional[str] = None,
        kind: str = "auto",
        max_chars: int = 900,
    ) -> dict[str, Any]:
        if not text or not text.strip():
            return {"ingested": [], "skipped": [{"reason": "empty text"}], "total_chunks": 0, "stats": self.stats()}
        resolved_kind = kind
        if resolved_kind in (None, "auto"):
            resolved_kind = "log" if is_log_text(text) else "doc"
        if resolved_kind not in ("doc", "log"):
            raise ValueError("kind must be 'doc', 'log' or 'auto'")
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
        if resolved_kind == "log":
            sid = sanitize_source_id(source_id or f"log-{slugify(title) if title else digest}")
            chunks = parse_log_text(text, sid, title=title or f"Log {sid}")
        else:
            sid = sanitize_source_id(source_id or f"doc-{slugify(title) if title else digest}")
            chunks = parse_markdown_or_text(text, sid, title=title, kind="doc", max_chars=max_chars)
        if not chunks:
            return {"ingested": [], "skipped": [{"source_id": sid, "reason": "no extractable content"}], "total_chunks": 0, "stats": self.stats()}
        return self.ingest_chunks(chunks)

    def ingest_file(
        self,
        path: Union[str, Path],
        source_id: Optional[str] = None,
        title: Optional[str] = None,
        kind: Optional[str] = None,
        max_chars: int = 900,
    ) -> dict[str, Any]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        try:
            chunks = parse_file(path, source_id=source_id, title=title, kind=kind, max_chars=max_chars)
        except PdfDependencyMissing as exc:
            return {"ingested": [], "skipped": [{"path": str(path), "reason": str(exc)}], "total_chunks": 0, "stats": self.stats()}
        if not chunks:
            return {"ingested": [], "skipped": [{"path": str(path), "reason": "no extractable content"}], "total_chunks": 0, "stats": self.stats()}
        return self.ingest_chunks(chunks)

    def ingest_paths(
        self,
        paths: Iterable[Union[str, Path]],
        kind: Optional[str] = None,
        max_chars: int = 900,
    ) -> dict[str, Any]:
        files: list[Path] = []
        skipped: list[dict[str, Any]] = []
        for raw in paths:
            p = Path(raw)
            if p.is_dir():
                files.extend(sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in _SUPPORTED_SUFFIXES))
            elif p.exists():
                files.append(p)
            else:
                skipped.append({"path": str(p), "reason": "file not found"})
        ingested: list[dict[str, Any]] = []
        total_chunks = 0
        for f in files:
            try:
                res = self.ingest_file(f, kind=kind, max_chars=max_chars)
            except Exception as exc:  # keep going on a bad file
                skipped.append({"path": str(f), "reason": f"{type(exc).__name__}: {exc}"})
                continue
            ingested.extend(res["ingested"])
            skipped.extend(res["skipped"])
            total_chunks += res["total_chunks"]
        return {"ingested": ingested, "skipped": skipped, "total_chunks": total_chunks, "stats": self.stats()}

    # ------------------------------------------------------------------ query
    def query(
        self,
        query: str,
        top_k: int = 8,
        hops: Optional[int] = None,
        use_reranker: Optional[bool] = None,
        use_llm: Optional[bool] = None,
        channels: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")
        result = self.retriever.retrieve(
            query,
            top_k=top_k,
            hops=hops,
            use_reranker=use_reranker,
            channels=tuple(channels) if channels else ("bm25", "vector", "graph"),
        )
        retrieved = [e.to_dict() for e in result.evidence]
        base: dict[str, Any] = {
            "query": query,
            "parsed_query": result.parsed,
            "seeds": result.seeds,
            "graph_paths": result.graph_paths,
            "retrieved": retrieved,
            "retrieval_config": result.config,
        }
        if not result.evidence:
            base.update(
                {
                    "answer": "No supporting evidence was found in the indexed corpus.",
                    "mode": "no-evidence",
                    "notes": [],
                    "citations": [],
                    "unsupported_claims": [],
                    "claims": [],
                    "stats": {
                        "total_claims": 0, "supported_claims": 0, "unsupported_claims": 0,
                        "citation_accuracy": 1.0, "total_citations": 0, "valid_citations": 0,
                        "invalid_citations": 0, "citation_validity": 1.0,
                    },
                }
            )
            return base

        composed = self.generator.generate(query, result, use_llm=use_llm)
        enforcer = CiteEnforcer(retrieved, strict=True)
        verdict = enforcer.enforce(composed.text, graph_paths=result.graph_paths)
        base.update(verdict)
        base["mode"] = composed.mode
        base["notes"] = composed.notes
        return base

    # ------------------------------------------------------------------ views
    def graph_view(self, node_type: Optional[str] = None) -> dict[str, Any]:
        return self.graph.to_dict(node_type=node_type)

    def stats(self) -> dict[str, Any]:
        return {
            "chunks": len(self.chunks),
            "sources": len(self.sources),
            "bm25_docs": len(self.bm25),
            "vectors": len(self.vectors),
            "embedder": self.embedder.config(),
            "graph": self.graph.stats(),
            "llm_enabled": self.generator.llm_enabled,
        }

    def health(self) -> dict[str, Any]:
        g = self.graph.stats()
        return {
            "status": "ok",
            "chunks": len(self.chunks),
            "sources": len(self.sources),
            "nodes": g["nodes"],
            "edges": g["edges"],
            "embedder": self.embedder.config().get("type"),
            "llm_enabled": self.generator.llm_enabled,
        }

    # ------------------------------------------------------------ persistence
    def save(self) -> None:
        if self.data_dir is None:
            return
        d = self.data_dir
        d.mkdir(parents=True, exist_ok=True)
        chunks_path = d / "chunks.jsonl"
        tmp = chunks_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for chunk in self.chunks.values():
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        tmp.replace(chunks_path)
        (d / "sources.json").write_text(json.dumps(self.sources, indent=1, ensure_ascii=False), encoding="utf-8")
        self.graph.save(d / "graph.json")
        self.bm25.save(d / "bm25.json")
        self.vectors.save(d)
        meta = {
            "version": 1,
            "embedder": self.embedder.config(),
            "chunks": len(self.chunks),
            "sources": sorted(self.sources),
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def load(self) -> bool:
        """Load persisted state from ``data_dir``. Returns False when nothing is stored."""
        if self.data_dir is None:
            return False
        d = self.data_dir
        chunks_path = d / "chunks.jsonl"
        if not chunks_path.exists():
            return False
        chunks: dict[str, Chunk] = {}
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                chunk = Chunk.from_dict(json.loads(line))
                chunks[chunk.chunk_id] = chunk
        self.chunks.clear()
        self.chunks.update(chunks)

        sources_path = d / "sources.json"
        self.sources = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.exists() else {}

        self.graph = GraphStore.load(d / "graph.json")
        self.bm25 = BM25Index.load(d / "bm25.json")
        if set(self.bm25.doc_ids) != set(self.chunks):
            self.bm25.rebuild(self.chunks.values())

        vectors = VectorStore(self.embedder)
        loaded = vectors.load(d)
        if not loaded or set(vectors.chunk_ids) != set(self.chunks):
            vectors.rebuild(self.chunks.values())
        self.vectors = vectors

        self.retriever.bm25 = self.bm25
        self.retriever.vector_store = self.vectors
        self.retriever.graph = self.graph
        return True
