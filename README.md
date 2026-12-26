# Hybrid GraphRAG Engine (`hybrid-graphrag`)

A hybrid retrieval-augmented generation engine for technical documentation, RFCs, and microservice crash logs that combines **BM25 lexical search**, **dense vector retrieval**, and **$k$-hop knowledge graph traversal** fused via **Reciprocal Rank Fusion (RRF)** with **strict source-citation enforcement**.

## Features

- **Document & Log Ingestion**: Parses Markdown, RFCs, PDFs (`pypdf` optional), and structured crash logs/stack traces (`src/graphrag/ingestion/`).
- **Entity & Dependency Graph**: Extracts services, error codes, endpoints, and directed relationships (`CALLS`, `DEPENDS_ON`, `TRIGGERS`, `DEFINED_IN`) into a NetworkX/SQLite-backed graph store (`src/graphrag/storage/graph_store.py`).
- **Hybrid Retrieval + RRF Fusion**: Runs BM25 + dense vector similarity + graph $k$-hop expansion in parallel and fuses rankings using $\text{RRF}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$ (`src/graphrag/retrieval/hybrid_fusion.py`).
- **Citation Enforcement**: Validates that every generated claim maps to a verified retrieved `[source_id]` (`src/graphrag/generation/cite_enforcer.py`).
- **FastAPI Service & Evaluation Harness**: Exposes `/ingest`, `/query`, and `/graph` (`src/graphrag/api.py`) plus multi-hop recall and citation accuracy benchmarks (`eval/evaluate.py`).

## Quickstart

```bash
pip install -e ".[dev]"
pytest
graphrag --help
```

## Project Layout

```text
hybrid-graphrag/
├── src/graphrag/
│   ├── ingestion/     # Document, log, and entity parsers
│   ├── storage/       # Graph, vector, and BM25 stores
│   ├── retrieval/     # Query parser, RRF fusion, reranker
│   ├── generation/    # Answer composer, LLM client, citation enforcer
│   ├── api.py         # FastAPI server
│   └── cli.py         # CLI entrypoint
├── sample_data/       # Sample service docs, RFCs, and incident logs
├── eval/              # Evaluation queries, runner, and reports
└── tests/             # Unit, API, and evaluation tests
```
