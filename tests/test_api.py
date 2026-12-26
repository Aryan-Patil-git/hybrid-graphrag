"""FastAPI service tests using TestClient and the httpx ASGI transport."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from graphrag.api import create_app
from graphrag.generation.cite_enforcer import CITATION_RE

DOC_TEXT = """# Token Service

token-service depends on redis-cache for token lookups.
token-service returns ERR_TOKEN_TIMEOUT when redis-cache runs out of memory.
"""

LOG_TEXT = (
    "2026-03-14T10:02:11.010Z ERROR [redis-cache] ERR_REDIS_OOM memory limit exceeded\n"
    "2026-03-14T10:02:11.125Z ERROR [token-service] ERR_TOKEN_TIMEOUT lookup failed: "
    "caused by redis-cache ERR_REDIS_OOM\n"
    "2026-03-14T10:02:11.240Z ERROR [gateway] ERR_GATEWAY_502 upstream token-service failed: HTTP 503\n"
)

CAUSAL_QUESTION = "Why does token-service return ERR_TOKEN_TIMEOUT when redis-cache runs out of memory?"


@pytest.fixture()
def isolated_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GRAPHRAG_LLM_BASE_URL", "GRAPHRAG_LLM_API_KEY", "GRAPHRAG_LLM_MODEL", "GRAPHRAG_LLM_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture()
def app(isolated_llm_env: None, tmp_path: Path):
    return create_app(data_dir=tmp_path / "data")


@pytest.fixture()
def client(app) -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


def _ingest_corpus(client: TestClient) -> dict:
    doc = client.post(
        "/ingest",
        json={"text": DOC_TEXT, "source_id": "doc-token-service", "title": "Token Service", "kind": "auto"},
    )
    assert doc.status_code == 200, doc.text
    log = client.post(
        "/ingest",
        json={"text": LOG_TEXT, "source_id": "log-oom-incident", "title": "OOM Incident", "kind": "auto"},
    )
    assert log.status_code == 200, log.text
    return {"doc": doc.json(), "log": log.json()}


# ---------------------------------------------------------------------------
# Health / stats / graph on an empty app
# ---------------------------------------------------------------------------


def test_health_stats_graph_and_sources_start_empty(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "chunks": 0,
        "sources": 0,
        "nodes": 0,
        "edges": 0,
        "embedder": "hashing",
        "llm_enabled": False,
    }

    stats = client.get("/stats").json()
    assert stats["chunks"] == 0 and stats["sources"] == 0
    assert stats["bm25_docs"] == 0 and stats["vectors"] == 0
    assert stats["embedder"]["type"] == "hashing"
    assert stats["graph"] == {
        "nodes": 0, "edges": 0, "node_types": {}, "edge_types": {}, "sources": [],
    }
    assert stats["llm_enabled"] is False

    graph = client.get("/graph").json()
    assert graph["nodes"] == [] and graph["edges"] == [] and graph["stats"]["nodes"] == 0
    assert client.get("/sources").json() == {"sources": []}


def test_query_on_empty_index_returns_no_evidence(isolated_llm_env: None, tmp_path: Path) -> None:
    with TestClient(create_app(data_dir=tmp_path / "empty")) as empty:
        res = empty.post("/query", json={"query": "Why did the cache run out of memory?"})
        assert res.status_code == 200
        body = res.json()
        assert body["mode"] == "no-evidence"
        assert body["answer"] == "No supporting evidence was found in the indexed corpus."
        assert body["retrieved"] == [] and body["graph_paths"] == [] and body["citations"] == []
        assert body["unsupported_claims"] == []
        assert body["stats"]["citation_accuracy"] == 1.0 and body["stats"]["total_claims"] == 0
        assert body["parsed_query"]["error_codes"] == []


# ---------------------------------------------------------------------------
# Ingestion + querying through the API
# ---------------------------------------------------------------------------


def test_ingest_text_query_flow_with_citations(client: TestClient) -> None:
    ing = _ingest_corpus(client)
    doc, log = ing["doc"], ing["log"]
    assert doc["skipped"] == []
    assert doc["ingested"][0]["source_id"] == "doc-token-service"
    assert doc["ingested"][0]["kind"] == "doc"
    assert doc["ingested"][0]["chunks"] >= 1 and doc["ingested"][0]["edges_extracted"] >= 2
    assert log["ingested"][0]["source_id"] == "log-oom-incident"
    assert log["ingested"][0]["kind"] == "log"  # kind='auto' detected log lines
    assert log["ingested"][0]["chunks"] == 3
    assert doc["stats"]["sources"] == 1 and log["stats"]["sources"] == 2
    total_chunks = doc["total_chunks"] + log["total_chunks"]
    assert log["stats"]["chunks"] == total_chunks

    health = client.get("/health").json()
    assert health["status"] == "ok" and health["chunks"] == total_chunks and health["sources"] == 2
    assert health["nodes"] > 0 and health["edges"] > 0

    stats = client.get("/stats").json()
    assert stats["chunks"] == total_chunks and stats["bm25_docs"] == total_chunks and stats["vectors"] == total_chunks
    assert stats["graph"]["edge_types"].get("TRIGGERS", 0) >= 3
    assert stats["graph"]["node_types"].get("Service", 0) >= 2
    assert stats["graph"]["node_types"].get("ErrorCode", 0) >= 2

    # Graph endpoint exposes typed nodes/edges with provenance
    graph = client.get("/graph").json()
    node_types = {n["id"]: n["type"] for n in graph["nodes"]}
    assert node_types["token-service"] == "Service"
    assert node_types["redis-cache"] == "Service"
    assert node_types["ERR_REDIS_OOM"] == "ErrorCode"
    assert node_types["ERR_TOKEN_TIMEOUT"] == "ErrorCode"
    assert all(e["source_id"] and e["chunk_id"] and e["line_start"] >= 1 for e in graph["edges"])
    assert any(e["type"] == "TRIGGERS" and e["source"] == "ERR_REDIS_OOM" and e["target"] == "ERR_TOKEN_TIMEOUT" for e in graph["edges"])

    filtered = client.get("/graph", params={"node_type": "ErrorCode"}).json()
    assert filtered["nodes"] and all(n["type"] == "ErrorCode" for n in filtered["nodes"])
    assert {n["id"] for n in filtered["nodes"]} >= {"ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", "HTTP_503"}
    assert filtered["edges"]  # edge list is unfiltered in this view

    sources = client.get("/sources").json()["sources"]
    assert {s["source_id"] for s in sources} == {"doc-token-service", "log-oom-incident"}
    for s in sources:
        assert {"source_id", "title", "kind", "chunks", "format"} <= set(s)

    # Query
    res = client.post("/query", json={"query": CAUSAL_QUESTION, "top_k": 2})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["query"] == CAUSAL_QUESTION
    assert body["mode"] == "extractive"
    assert body["notes"] == []
    assert "ERR_TOKEN_TIMEOUT" in body["answer"] and "ERR_REDIS_OOM" in body["answer"]
    assert body["unsupported_claims"] == [] and body["stats"]["unsupported_claims"] == 0
    assert body["stats"]["citation_accuracy"] == 1.0 and body["stats"]["citation_validity"] == 1.0
    assert body["citations"], "answer must carry resolved citations"
    answer_tokens = CITATION_RE.findall(body["answer"])
    assert answer_tokens and all(f"[{sid}:{loc}]" in body["answer"] for sid, loc in answer_tokens)
    assert [c["citation"] for c in body["citations"]] == [f"[{sid}:{loc}]" for sid, loc in dict.fromkeys(answer_tokens)]

    # Graph paths are ranked, typed and point at ERR_REDIS_OOM -> ERR_TOKEN_TIMEOUT
    assert body["graph_paths"]
    assert any("ERR_REDIS_OOM -[TRIGGERS]-> ERR_TOKEN_TIMEOUT" in p["text"] for p in body["graph_paths"])
    assert {"ERR_TOKEN_TIMEOUT", "token-service", "redis-cache"} <= set(body["seeds"])
    assert body["parsed_query"]["error_codes"] == ["ERR_TOKEN_TIMEOUT"]
    assert body["parsed_query"]["services"] == ["token-service", "redis-cache"]
    cfg = body["retrieval_config"]
    assert cfg["channels"] == ["bm25", "vector", "graph"] and cfg["use_reranker"] is True and cfg["top_k"] == 2

    # Retrieved evidence carries provenance and includes the chunks backing the answer
    assert body["retrieved"]
    assert all({"chunk_id", "source_id", "kind", "text", "line_start", "line_end", "citation"} <= set(ev) for ev in body["retrieved"])
    cited_chunk_ids = {c["chunk_id"] for c in body["citations"]}
    assert cited_chunk_ids <= {ev["chunk_id"] for ev in body["retrieved"]}
    assert any(ev["kind"] == "log" for ev in body["retrieved"])
    assert any(ev["added_for_path"] for ev in body["retrieved"])

    # Overrides: disable reranker, disable graph expansion
    plain = client.post("/query", json={"query": CAUSAL_QUESTION, "top_k": 3, "use_reranker": False}).json()
    assert plain["retrieval_config"]["use_reranker"] is False
    assert all(ev["rerank_score"] == 0.0 for ev in plain["retrieved"])
    assert plain["stats"]["citation_accuracy"] == 1.0

    no_graph = client.post("/query", json={"query": CAUSAL_QUESTION, "hops": 0}).json()
    assert no_graph["graph_paths"] == []
    assert not any(ev["added_for_path"] for ev in no_graph["retrieved"])

    # LLM requested but not configured -> extractive answer plus an explicit note
    fallback = client.post("/query", json={"query": CAUSAL_QUESTION, "use_llm": True}).json()
    assert fallback["mode"] == "extractive"
    assert any("llm-not-configured" in note for note in fallback["notes"])
    assert fallback["stats"]["citation_accuracy"] == 1.0


def test_ingest_files_and_directories_via_paths(client: TestClient, tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "token-service.md").write_text(DOC_TEXT, encoding="utf-8")
    (corpus / "incident.log").write_text(LOG_TEXT, encoding="utf-8")
    (corpus / "ignored.bin").write_bytes(b"\x00\x01\x02")

    res = client.post("/ingest", json={"paths": [str(corpus)]})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["skipped"] == []
    by_id = {i["source_id"]: i for i in body["ingested"]}
    assert set(by_id) == {"doc-token-service", "log-incident"}
    assert by_id["doc-token-service"]["kind"] == "doc" and by_id["log-incident"]["kind"] == "log"
    assert body["total_chunks"] == sum(i["chunks"] for i in body["ingested"])
    assert body["stats"]["sources"] == 2

    # single path ingest uses the explicit source_id/title/kind overrides
    extra = tmp_path / "extra.txt"
    extra.write_text("# Extra\n\ngateway calls token-service for authorization.\n", encoding="utf-8")
    single = client.post("/ingest", json={"path": str(extra), "source_id": "doc-extra", "kind": "doc"}).json()
    assert single["ingested"][0]["source_id"] == "doc-extra" and single["ingested"][0]["kind"] == "doc"
    assert not single["skipped"]

    # missing entries in a paths list are reported as skipped, existing ones still ingest
    partial = client.post("/ingest", json={"paths": [str(corpus / "token-service.md"), str(tmp_path / "missing.md")]})
    assert partial.status_code == 200
    partial_body = partial.json()
    assert len(partial_body["ingested"]) == 1
    assert partial_body["skipped"] == [{"path": str(tmp_path / "missing.md"), "reason": "file not found"}]

    # re-ingesting a source replaces it instead of duplicating
    before_again = partial_body["stats"]
    again = client.post("/ingest", json={"text": DOC_TEXT, "source_id": "doc-token-service"}).json()
    assert again["ingested"][0]["source_id"] == "doc-token-service"
    assert again["stats"]["sources"] == 3  # doc-token-service + log-incident + doc-extra
    assert again["stats"]["chunks"] == before_again["chunks"]
    assert again["stats"]["graph"]["edges"] == before_again["graph"]["edges"]


# ---------------------------------------------------------------------------
# Validation / error handling
# ---------------------------------------------------------------------------


def test_ingest_validation_errors(client: TestClient, tmp_path: Path) -> None:
    empty = client.post("/ingest", json={})
    assert empty.status_code == 400 and "Provide 'text', 'path' or 'paths'" in empty.json()["detail"]

    bad_kind = client.post("/ingest", json={"text": DOC_TEXT, "kind": "bogus"})
    assert bad_kind.status_code == 400 and "kind must be" in bad_kind.json()["detail"]

    missing = client.post("/ingest", json={"path": str(tmp_path / "nope.md")})
    assert missing.status_code == 404 and "File not found" in missing.json()["detail"]

    too_small = client.post("/ingest", json={"text": DOC_TEXT, "max_chars": 50})
    assert too_small.status_code == 422

    empty_text = client.post("/ingest", json={"text": "   ", "source_id": "doc-blank"})
    assert empty_text.status_code == 200
    assert empty_text.json()["ingested"] == [] and empty_text.json()["skipped"][0]["reason"] == "empty text"

    # a file with no parseable content is reported as a structured skip
    empty_file = tmp_path / "empty.md"
    empty_file.write_text("   \n\n", encoding="utf-8")
    skipped = client.post("/ingest", json={"paths": [str(empty_file)]})
    assert skipped.status_code == 200
    assert skipped.json()["ingested"] == []
    assert skipped.json()["skipped"] == [{"path": str(empty_file), "reason": "no extractable content"}]
    assert client.get("/health").json()["chunks"] == 0


def test_query_validation_errors(client: TestClient) -> None:
    _ingest_corpus(client)
    blank = client.post("/query", json={"query": "   "})
    assert blank.status_code == 400 and "non-empty" in blank.json()["detail"]
    missing = client.post("/query", json={})
    assert missing.status_code == 422
    empty = client.post("/query", json={"query": ""})
    assert empty.status_code == 422
    assert client.post("/query", json={"query": CAUSAL_QUESTION, "top_k": 0}).status_code == 422
    assert client.post("/query", json={"query": CAUSAL_QUESTION, "top_k": 51}).status_code == 422
    assert client.post("/query", json={"query": CAUSAL_QUESTION, "hops": 9}).status_code == 422


# ---------------------------------------------------------------------------
# Persistence and httpx transport
# ---------------------------------------------------------------------------


def test_state_survives_app_restart_with_same_data_dir(isolated_llm_env: None, tmp_path: Path) -> None:
    data_dir = tmp_path / "persisted"
    with TestClient(create_app(data_dir=data_dir)) as first:
        _ingest_corpus(first)
        before = first.get("/stats").json()
        first_answer = first.post("/query", json={"query": CAUSAL_QUESTION}).json()

    assert (data_dir / "chunks.jsonl").exists() and (data_dir / "graph.json").exists()
    assert (data_dir / "vectors.npz").exists() and (data_dir / "bm25.json").exists()

    with TestClient(create_app(data_dir=data_dir)) as second:
        after = second.get("/stats").json()
        assert after["chunks"] == before["chunks"] and after["sources"] == before["sources"]
        assert after["graph"]["edges"] == before["graph"]["edges"]
        assert after["graph"]["nodes"] == before["graph"]["nodes"]
        assert after["vectors"] == before["vectors"]
        answer = second.post("/query", json={"query": CAUSAL_QUESTION}).json()
        assert answer["answer"] == first_answer["answer"]
        assert [c["citation"] for c in answer["citations"]] == [c["citation"] for c in first_answer["citations"]]
        assert answer["stats"]["citation_accuracy"] == 1.0


def test_async_httpx_client_against_asgi_app(isolated_llm_env: None, tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path / "async")
    with TestClient(app) as setup_client:
        _ingest_corpus(setup_client)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://graphrag.test") as ac:
            health = await ac.get("/health")
            assert health.status_code == 200 and health.json()["status"] == "ok"
            assert health.json()["sources"] == 2

            graph = await ac.get("/graph", params={"node_type": "Service"})
            assert graph.status_code == 200
            assert {n["id"] for n in graph.json()["nodes"]} >= {"token-service", "redis-cache", "gateway"}

            query = await ac.post("/query", json={"query": CAUSAL_QUESTION, "top_k": 3})
            assert query.status_code == 200
            payload = query.json()
            assert payload["stats"]["citation_accuracy"] == 1.0
            assert payload["graph_paths"] and re.search(r"\[[A-Za-z0-9_.\-]+:(?:L\d+(?:-L?\d+)?|p\d+)\]", payload["answer"])

            bad = await ac.post("/query", json={"query": "   "})
            assert bad.status_code == 400

    asyncio.run(scenario())
