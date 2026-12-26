"""FastAPI service for the Hybrid GraphRAG engine.

Run with::

    python -m graphrag.api --data-dir data --host 127.0.0.1 --port 8000

or construct an app programmatically::

    from graphrag.api import create_app
    app = create_app(data_dir="data")
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Optional, Union

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import __version__
from .engine import GraphRAGEngine


class IngestRequest(BaseModel):
    text: Optional[str] = Field(default=None, description="Raw document or log text")
    source_id: Optional[str] = Field(default=None, description="Stable source identifier used in citations")
    title: Optional[str] = Field(default=None, description="Human readable document/log title")
    kind: str = Field(default="auto", description="'doc', 'log' or 'auto'")
    path: Optional[str] = Field(default=None, description="Single file path to ingest")
    paths: Optional[list[str]] = Field(default=None, description="List of files or directories to ingest")
    max_chars: int = Field(default=900, ge=100, le=8000, description="Maximum characters per document chunk")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural-language question")
    top_k: int = Field(default=8, ge=1, le=50)
    hops: Optional[int] = Field(default=None, ge=0, le=5, description="Graph expansion depth (default from engine config)")
    use_reranker: Optional[bool] = Field(default=None, description="Override reranker on/off")
    use_llm: Optional[bool] = Field(default=None, description="Request LLM answer (falls back to extractive if unavailable)")


def _merge_results(results: list[dict[str, Any]], engine: GraphRAGEngine) -> dict[str, Any]:
    ingested: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    total = 0
    for res in results:
        ingested.extend(res.get("ingested", []))
        skipped.extend(res.get("skipped", []))
        total += int(res.get("total_chunks", 0))
    return {"ingested": ingested, "skipped": skipped, "total_chunks": total, "stats": engine.stats()}


def create_app(
    data_dir: Optional[Union[str, Path]] = None,
    embedder: Union[str, Any] = "hashing",
    engine: Optional[GraphRAGEngine] = None,
    **engine_kwargs: Any,
) -> FastAPI:
    """Build a FastAPI app bound to a data directory (persistent if provided)."""
    app = FastAPI(
        title="Hybrid GraphRAG Engine",
        version=__version__,
        description="BM25 + dense vectors + knowledge graph retrieval with strict citation enforcement.",
    )
    app.state.engine = engine or GraphRAGEngine(data_dir=data_dir, embedder=embedder, **engine_kwargs)

    def eng() -> GraphRAGEngine:
        return app.state.engine

    @app.get("/health")
    def health() -> dict[str, Any]:
        return eng().health()

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return eng().stats()

    @app.get("/sources")
    def sources() -> dict[str, Any]:
        return {"sources": list(eng().sources.values())}

    @app.get("/graph")
    def graph(node_type: Optional[str] = Query(default=None, description="Filter nodes by type (Service, ErrorCode, API, Document)")) -> dict[str, Any]:
        return eng().graph_view(node_type=node_type)

    @app.post("/ingest")
    def ingest(req: IngestRequest) -> dict[str, Any]:
        if req.text is None and req.path is None and not req.paths:
            raise HTTPException(status_code=400, detail="Provide 'text', 'path' or 'paths' to ingest.")
        if req.kind not in ("auto", "doc", "log"):
            raise HTTPException(status_code=400, detail="kind must be 'auto', 'doc' or 'log'.")
        results: list[dict[str, Any]] = []
        if req.paths:
            results.append(eng().ingest_paths(req.paths, kind=None if req.kind == "auto" else req.kind, max_chars=req.max_chars))
        if req.path:
            try:
                results.append(
                    eng().ingest_file(
                        req.path, source_id=req.source_id, title=req.title,
                        kind=None if req.kind == "auto" else req.kind, max_chars=req.max_chars,
                    )
                )
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        if req.text is not None:
            try:
                results.append(
                    eng().ingest_text(
                        req.text, source_id=req.source_id, title=req.title, kind=req.kind, max_chars=req.max_chars
                    )
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _merge_results(results, eng())

    @app.post("/query")
    def query(req: QueryRequest) -> dict[str, Any]:
        try:
            return eng().query(
                req.query,
                top_k=req.top_k,
                hops=req.hops,
                use_reranker=req.use_reranker,
                use_llm=req.use_llm,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


# Convenience ASGI app for `uvicorn graphrag.api:app` (set GRAPHRAG_DATA_DIR to persist).
app = create_app(data_dir=os.environ.get("GRAPHRAG_DATA_DIR") or None)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Hybrid GraphRAG FastAPI server")
    parser.add_argument("--data-dir", default=os.environ.get("GRAPHRAG_DATA_DIR", "data"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--embedder", default="hashing", help="'hashing' (offline) or 'sentence-transformers'")
    parser.add_argument("--no-reranker", action="store_true")
    args = parser.parse_args(argv)

    import uvicorn

    application = create_app(
        data_dir=args.data_dir,
        embedder=args.embedder,
        use_reranker=not args.no_reranker,
    )
    uvicorn.run(application, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
