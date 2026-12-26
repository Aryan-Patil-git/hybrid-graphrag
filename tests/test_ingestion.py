"""Chunking, metadata, RFC section detection, PDF handling and engine ingestion."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphrag.engine import GraphRAGEngine
from graphrag.ingestion import pdf_parser
from graphrag.ingestion.pdf_parser import (
    PdfDependencyMissing,
    chunk_lines,
    parse_file,
    parse_markdown_or_text,
    parse_pdf,
)

DOC = """# Auth Service

Intro line about auth-service.

## Endpoints

auth-service exposes POST /v1/auth/validate.
It calls token-service for validation.

## Errors

auth-service returns ERR_AUTH_503 when token-service times out.
"""


def test_markdown_chunks_have_strict_metadata_and_line_ranges() -> None:
    chunks = parse_markdown_or_text(DOC, source_id="doc-auth-service", title="Auth Service", kind="doc")
    assert len(chunks) == 3
    lines = DOC.split("\n")
    for chunk in chunks:
        assert chunk.source_id == "doc-auth-service"
        assert chunk.title == "Auth Service"
        assert chunk.kind == "doc"
        assert chunk.page is None
        assert 1 <= chunk.line_start <= chunk.line_end <= len(lines)
        assert chunk.chunk_id.startswith("doc-auth-service#c")
        assert chunk.metadata["format"] == "markdown"
        # the chunk text must match the declared line span exactly
        assert chunk.text == "\n".join(lines[chunk.line_start - 1 : chunk.line_end])

    assert chunks[0].section == "Auth Service"
    assert (chunks[0].line_start, chunks[0].line_end) == (3, 3)
    assert chunks[0].citation() == "[doc-auth-service:L3-L3]"
    assert chunks[1].section == "Endpoints"
    assert "POST /v1/auth/validate" in chunks[1].text
    assert chunks[2].section == "Errors"
    assert "ERR_AUTH_503" in chunks[2].text


def test_rfc_style_numbered_headings_become_sections() -> None:
    text = (
        "1. Introduction\n\n"
        "Intro paragraph.\n\n"
        "2.1. 503 Service Unavailable\n\n"
        "The 503 (Service Unavailable) status code is retryable.\n\n"
        "3. Retry-After\n\n"
        "Retry-After tells a client how long to wait.\n"
    )
    chunks = parse_markdown_or_text(text, source_id="doc-rfc", title="RFC Excerpt")
    sections = [c.section for c in chunks]
    assert "1. Introduction" in sections
    assert "2.1. 503 Service Unavailable" in sections
    assert "3. Retry-After" in sections
    assert len(chunks) == 3
    # A single prose line ending with a period is NOT a heading.
    assert chunks[0].text == "Intro paragraph."
    assert "503 (Service Unavailable)" in chunks[1].text


def test_chunk_lines_respects_max_chars_and_overlap() -> None:
    numbered = [(i, f"line {i} " + "word " * 4) for i in range(1, 16)]
    chunks = chunk_lines(numbered, max_chars=80, overlap_lines=1)
    assert len(chunks) > 3
    for text, start, end in chunks:
        assert len(text) <= 80
        assert 1 <= start <= end <= 15
    # overlap_lines=1 repeats the previous chunk's last line at the start of the next
    assert chunks[1][1] == chunks[0][2]
    no_overlap = chunk_lines(numbered, max_chars=80, overlap_lines=0)
    assert all(no_overlap[i + 1][1] > no_overlap[i][2] for i in range(len(no_overlap) - 1))


def test_chunk_lines_splits_very_long_single_line() -> None:
    long_line = " ".join(f"token{i}" for i in range(80))
    chunks = chunk_lines([(7, long_line)], max_chars=60, overlap_lines=0)
    assert len(chunks) > 2
    assert all(len(text) <= 60 for text, _s, _e in chunks)
    assert all((s, e) == (7, 7) for _t, s, e in chunks)
    assert "token0" in chunks[0][0]


def test_parse_markdown_or_text_handles_empty_and_crlf_and_title_detection() -> None:
    assert parse_markdown_or_text("   \n\n", "doc-empty") == []
    chunks = parse_markdown_or_text("# My Title\r\n\r\nBody line.\r\n", "doc-t")
    assert chunks[0].title == "My Title"
    assert "\r" not in chunks[0].text
    assert [c.chunk_id for c in chunks] == ["doc-t#c000"]
    # plain text without a heading falls back to the first non-empty line as title
    plain = parse_markdown_or_text("Plain text title\nsecond line\n", "doc-plain")
    assert plain[0].title.startswith("Plain text title")


def test_parse_file_dispatches_markdown_text_and_logs(tmp_path: Path, sample_data_dir: Path) -> None:
    md = tmp_path / "auth-service.md"
    md.write_text(DOC, encoding="utf-8")
    chunks = parse_file(md)
    assert chunks[0].source_id == "doc-auth-service"
    assert chunks[0].title == "Auth Service"
    assert chunks[0].metadata["format"] == "md"

    txt = tmp_path / "notes.txt"
    txt.write_text("1. Overview\n\nA plain text document about gateway.\n", encoding="utf-8")
    txt_chunks = parse_file(txt)
    assert txt_chunks[0].kind == "doc"
    assert txt_chunks[0].section == "1. Overview"

    log_chunks = parse_file(sample_data_dir / "logs" / "incident-2026-03-14.log")
    assert len(log_chunks) >= 5
    assert all(c.kind == "log" and c.source_id == "log-incident-2026-03-14" for c in log_chunks)

    with pytest.raises(FileNotFoundError):
        parse_file(tmp_path / "does-not-exist.md")


def test_pdf_without_pypdf_raises_and_engine_skips_gracefully(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing() -> None:
        raise PdfDependencyMissing("pypdf is not installed; PDF ingestion is unavailable.")

    monkeypatch.setattr(pdf_parser, "_load_pypdf", _missing)
    fake_pdf = tmp_path / "manual.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")
    with pytest.raises(PdfDependencyMissing):
        parse_pdf(fake_pdf, "doc-manual")

    engine = GraphRAGEngine(data_dir=tmp_path / "data")
    result = engine.ingest_file(fake_pdf)
    assert result["ingested"] == []
    assert result["skipped"] and "pypdf" in result["skipped"][0]["reason"]
    assert engine.stats()["chunks"] == 0


def test_pdf_parsing_uses_page_locators_with_fake_pypdf(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakeReader:
        def __init__(self, _source: object) -> None:
            self.pages = [
                FakePage("Cover page without useful content."),
                FakePage("auth-service returns ERR_AUTH_503 when token-service times out."),
                FakePage("   "),
                FakePage("gateway maps ERR_AUTH_503 to HTTP 503."),
            ]
            self.metadata = {"/Title": "Platform Runbook"}
            self.is_encrypted = False

    class FakePypdf:
        PdfReader = FakeReader

    monkeypatch.setattr(pdf_parser, "_load_pypdf", lambda: FakePypdf)
    chunks = parse_pdf(b"%PDF-1.4 fake bytes", "doc-runbook")
    assert [c.page for c in chunks] == [1, 2, 4]
    assert chunks[0].title == "Platform Runbook"
    assert chunks[1].citation() == "[doc-runbook:p2]"
    assert chunks[1].metadata["format"] == "pdf"
    assert chunks[1].line_start == 1
    assert chunks[0].title == "Platform Runbook"
    assert "ERR_AUTH_503" in chunks[1].text


def test_engine_ingest_replaces_source_and_persists(fresh_engine: GraphRAGEngine, tmp_path: Path) -> None:
    first = fresh_engine.ingest_text(
        "# Token Service\n\ntoken-service calls redis-cache for token lookups.\n"
        "token-service returns ERR_TOKEN_TIMEOUT when redis-cache is slow.\n",
        source_id="doc-token-service",
        title="Token Service",
    )
    assert first["ingested"][0]["chunks"] >= 1
    first_chunks = fresh_engine.stats()["chunks"]
    first_edges = fresh_engine.stats()["graph"]["edges"]
    assert first_chunks >= 1 and first_edges >= 1

    # Re-ingesting the same source_id must replace, not duplicate, its chunks/edges.
    second = fresh_engine.ingest_text(
        "# Token Service\n\ntoken-service depends on postgres for the token registry.\n",
        source_id="doc-token-service",
        title="Token Service",
    )
    assert second["ingested"][0]["chunks"] >= 1
    assert fresh_engine.stats()["sources"] == 1
    assert fresh_engine.bm25.search("redis") == []
    assert fresh_engine.bm25.search("postgres")
    all_text = " ".join(c.text for c in fresh_engine.chunks.values())
    assert "redis-cache" not in all_text
    assert fresh_engine.stats()["graph"]["node_types"].get("Document") == 1

    # Persisted files exist and a new engine loads the exact same state.
    data_dir = fresh_engine.data_dir
    assert data_dir is not None
    for name in ("chunks.jsonl", "sources.json", "graph.json", "bm25.json", "vectors.npz", "vectors.json", "meta.json"):
        assert (data_dir / name).exists(), name
    lines = (data_dir / "chunks.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == fresh_engine.stats()["chunks"]
    record = json.loads(lines[0])
    assert {"chunk_id", "source_id", "title", "kind", "text", "line_start", "line_end"} <= set(record)

    reloaded = GraphRAGEngine(data_dir=data_dir)
    assert reloaded.stats()["chunks"] == fresh_engine.stats()["chunks"]
    assert reloaded.stats()["sources"] == 1
    assert reloaded.stats()["bm25_docs"] == fresh_engine.stats()["chunks"]
    assert reloaded.stats()["graph"]["edges"] == fresh_engine.stats()["graph"]["edges"]
    assert reloaded.bm25.search("postgres")
    hits = reloaded.vectors.search("postgres token registry", top_k=3)
    assert hits and hits[0][1] > 0
    assert reloaded.sources["doc-token-service"]["title"] == "Token Service"


def test_engine_ingest_paths_reports_missing_files(fresh_engine: GraphRAGEngine, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fresh_engine.ingest_file(tmp_path / "nope.md")
    result = fresh_engine.ingest_paths([tmp_path / "missing", tmp_path / "also-missing.log"])
    assert result["ingested"] == []
    assert len(result["skipped"]) == 2
    assert all(item["reason"] == "file not found" for item in result["skipped"])
    bad_kind_result = fresh_engine.ingest_paths([tmp_path / "missing"], kind="bogus")
    assert bad_kind_result["ingested"] == []


def test_engine_ingest_text_auto_kind_and_empty(fresh_engine: GraphRAGEngine) -> None:
    intro = fresh_engine.ingest_text(
        "# Payment Service\n\npayment-service calls bank-gateway to authorize cards.\n",
        title="Payment Service",
        kind="auto",
    )
    assert intro["ingested"][0]["kind"] == "doc"
    assert intro["ingested"][0]["source_id"].startswith("doc-")

    log_text = (
        "2026-03-14T10:02:11.010Z ERROR [redis-cache] request_id=req-1 ERR_REDIS_OOM memory limit exceeded\n"
        "2026-03-14T10:02:11.125Z ERROR [token-service] request_id=req-1 ERR_TOKEN_TIMEOUT lookup failed: "
        "caused by redis-cache ERR_REDIS_OOM\n"
    )
    log_res = fresh_engine.ingest_text(log_text, title="OOM Incident", kind="auto")
    assert log_res["ingested"][0]["kind"] == "log"
    assert log_res["ingested"][0]["source_id"] == "log-oom-incident"

    empty = fresh_engine.ingest_text("   ", source_id="doc-empty")
    assert empty["ingested"] == [] and empty["skipped"]
    with pytest.raises(ValueError):
        fresh_engine.ingest_text("hello", kind="invalid")
