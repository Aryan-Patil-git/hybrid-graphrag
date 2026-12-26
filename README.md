# Hybrid GraphRAG Engine (`hybrid-graphrag`)

[![CI](https://github.com/Aryan-Patil-git/hybrid-graphrag/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryan-Patil-git/hybrid-graphrag/actions/workflows/ci.yml)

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

## Architecture

```mermaid
flowchart LR
    Docs["Docs, RFCs, PDFs\n& Crash Logs"] --> Ingest["Ingestion & Entity\nExtraction"]
    Ingest --> BM25["BM25 Lexical Index"]
    Ingest --> Vec["Dense Vector Store"]
    Ingest --> KG["Knowledge Graph\n(NetworkX / SQLite)"]
    Query["User Query"] --> BM25 & Vec & KG
    BM25 & Vec & KG --> RRF["Reciprocal Rank Fusion\n& Reranker"]
    RRF --> Gen["Answer Composer"]
    Gen --> Cite["Strict Citation\nEnforcer"]
    Cite --> Resp["Cited Response\n(CLI / FastAPI)"]
```

## Reproducible Evaluation Results

> **Dataset disclosure:** Measured on the bundled 12-query evaluation benchmark (`eval/queries.json`) over `sample_data/` (service docs, RFC 9110 excerpt, and microservice incident logs).

Reproduce locally:
```bash
python eval/evaluate.py
```

Full report: [eval/report.txt](eval/report.txt)

| Mode | Citation Accuracy | Citation Validity | Unsupported Claims | Entity Recall | Source Recall | Multi-Hop Recall | Full Chain |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 1.000 | 1.000 | 0 | 0.931 | 1.000 | 0.000 | 0.000 |
| `vector` | 1.000 | 1.000 | 0 | 0.917 | 1.000 | 0.000 | 0.000 |
| `hybrid-no-graph` | 1.000 | 1.000 | 0 | 0.931 | 0.958 | 0.000 | 0.000 |
| **`full` (Hybrid + Graph)** | **1.000** | **1.000** | **0** | **1.000** | **1.000** | **1.000** | **1.000** |

- **Test Suite:** `100 passed` via `pytest` (verified on Python 3.10 & 3.12 in CI).

## Known Limitations & Future Improvements

- **Corpus size:** Bundled evaluation runs on 12 curated queries over `sample_data/` (service docs, RFC 9110 excerpt, and incident logs); larger corpora will require an external vector database (e.g., Qdrant/FAISS) and incremental graph updates.
- **Entity extraction:** Regex/rule-based technical entity extraction works well for structured service names and error codes, but unstructured prose benefits from NER/LLM-assisted extraction.
- **Future work:** Add streaming FastAPI responses, pluggable FAISS/pgvector backends, and benchmark against larger multi-hop QA datasets.
