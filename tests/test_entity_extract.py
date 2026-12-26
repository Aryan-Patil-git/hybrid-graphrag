"""Entity / relation extraction and typed, provenance-carrying edges."""
from __future__ import annotations

from graphrag.ingestion.entity_extract import (
    EdgeSpec,
    extract_chunk,
    extract_entities,
    find_api_mentions,
    find_error_mentions,
    find_service_mentions,
)
from graphrag.ingestion.log_parser import parse_log_text
from graphrag.models import Chunk


def _edges(extracted: dict, bucket: str) -> set[tuple[str, str]]:
    return set(extracted[bucket])


def test_service_error_and_api_mention_finders() -> None:
    services = [m.name for m in find_service_mentions(
        "auth-service calls token-service, ServiceA and ServiceB use postgres and redis-cache via gateway; service=payment-service."
    )]
    assert {"auth-service", "token-service", "ServiceA", "ServiceB", "postgres", "redis-cache", "gateway", "payment-service"} <= set(services)
    # generic hyphenated phrases are not services
    assert "service-to-service" not in [m.name for m in find_service_mentions("service-to-service calls are traced")]

    errors = [m.name for m in find_error_mentions(
        "ERR_AUTH_503, ERR_TOKEN_TIMEOUT and TIMEOUT follow HTTP 503 or 504 (Gateway Timeout); client saw returned 429 and HTTP/1.1 502."
    )]
    assert {"ERR_AUTH_503", "ERR_TOKEN_TIMEOUT", "TIMEOUT", "HTTP_503", "HTTP_504", "HTTP_429", "HTTP_502"} <= set(errors)
    # plain numbers / units are not status codes
    assert all(not e.startswith("HTTP_") for e in [m.name for m in find_error_mentions("2000 ms, 512 mb, 429 requests, 3 retries at 503 ms")])

    apis = [m.name for m in find_api_mentions("gateway exposes POST /v1/checkout and GET /v1/checkout/{order_id}, plus bare /v1/health.")]
    assert "POST /v1/checkout" in apis
    assert "GET /v1/checkout/{order_id}" in apis
    assert "ANY /v1/health" in apis


def test_extract_entities_typed_edges() -> None:
    calls = extract_entities("auth-service calls token-service to validate session tokens.")
    assert ("auth-service", "token-service") in _edges(calls, "calls")
    assert {"auth-service", "token-service"} <= set(calls["services"])

    depends = extract_entities("checkout-service depends on postgres for durable order storage.")
    assert ("checkout-service", "postgres") in _edges(depends, "depends_on")

    camel = extract_entities("ServiceA calls ServiceB during startup.")
    assert ("ServiceA", "ServiceB") in _edges(camel, "calls")
    assert {"ServiceA", "ServiceB"} <= set(camel["services"])

    trigger = extract_entities("ERR_TOKEN_TIMEOUT causes ERR_AUTH_503 in auth-service.")
    assert ("ERR_TOKEN_TIMEOUT", "ERR_AUTH_503") in _edges(trigger, "triggers")
    assert {"ERR_TOKEN_TIMEOUT", "ERR_AUTH_503"} <= set(trigger["error_codes"])

    returned = extract_entities("auth-service returns ERR_AUTH_503 when token-service does not respond within 2000 ms.")
    assert ("auth-service", "ERR_AUTH_503") in _edges(returned, "triggers")
    assert "HTTP_2000" not in returned["error_codes"]

    exposes = extract_entities("gateway exposes POST /v1/checkout to start a checkout flow.")
    assert ("gateway", "POST /v1/checkout") in _edges(exposes, "exposes")
    assert "POST /v1/checkout" in exposes["apis"]

    http = extract_entities("After HTTP 503 the client retried GET /v1/health.")
    assert "HTTP_503" in http["error_codes"]
    assert "GET /v1/health" in http["apis"]

    reason = extract_entities("The 503 (Service Unavailable) response is retryable after Retry-After.")
    assert "HTTP_503" in reason["error_codes"]


def test_extract_entities_uses_default_service_for_implicit_subject() -> None:
    out = extract_entities("returns ERR_PAYMENT_TIMEOUT after one retry.", default_service="payment-service")
    assert ("payment-service", "ERR_PAYMENT_TIMEOUT") in _edges(out, "triggers")
    # explicit subject beats default
    out2 = extract_entities(
        "payment-service returns ERR_PAYMENT_TIMEOUT when bank-gateway times out.",
        default_service="checkout-service",
    )
    assert ("payment-service", "ERR_PAYMENT_TIMEOUT") in _edges(out2, "triggers")


def test_extract_chunk_adds_defined_in_and_exposes_with_provenance() -> None:
    chunk = Chunk(
        chunk_id="doc-payment#c000",
        source_id="doc-payment",
        title="Payment Service",
        kind="doc",
        text=(
            "## Error handling\n\n"
            "payment-service exposes POST /v1/payments/charge.\n"
            "payment-service returns ERR_PAYMENT_TIMEOUT when bank-gateway times out.\n"
        ),
        line_start=10,
        line_end=13,
    )
    extraction = extract_chunk(chunk, default_service="payment-service")
    edges = extraction.edges
    assert all(isinstance(e, EdgeSpec) for e in edges)
    assert all(e.source_id == "doc-payment" and e.chunk_id == "doc-payment#c000" for e in edges)
    assert all(10 <= e.line_start <= e.line_end <= 13 for e in edges)
    triples = {(e.source, e.type, e.target) for e in edges}
    assert ("payment-service", "EXPOSES", "POST /v1/payments/charge") in triples
    assert ("payment-service", "TRIGGERS", "ERR_PAYMENT_TIMEOUT") in triples
    assert ("ERR_PAYMENT_TIMEOUT", "DEFINED_IN", "doc:doc-payment") in triples
    assert ("POST /v1/payments/charge", "DEFINED_IN", "doc:doc-payment") in triples
    assert ("payment-service", "DEFINED_IN", "doc:doc-payment") in triples
    assert ("bank-gateway", "DEFINED_IN", "doc:doc-payment") in triples
    # nodes carry their type
    assert extraction.nodes["ERR_PAYMENT_TIMEOUT"]["type"] == "ErrorCode"
    assert extraction.nodes["POST /v1/payments/charge"]["type"] == "API"
    assert extraction.nodes["doc:doc-payment"]["type"] == "Document"
    assert extraction.nodes["bank-gateway"]["type"] == "Service"
    # de-duplicated: no repeated (source, type, target)
    assert len(triples) == len(edges)
    # provenance lines point at the actual sentence lines (12: expose, 13: return)
    by_triple = {(e.source, e.type, e.target): e for e in edges}
    assert by_triple[("payment-service", "EXPOSES", "POST /v1/payments/charge")].line_start == 12
    assert by_triple[("payment-service", "TRIGGERS", "ERR_PAYMENT_TIMEOUT")].line_start == 13


def test_log_chunk_extraction_causal_edges() -> None:
    text = (
        "2026-03-14T10:02:11.125Z ERROR [token-service] request_id=req-1 ERR_TOKEN_TIMEOUT "
        "lookup failed after retries: caused by redis-cache ERR_REDIS_OOM\n"
    )
    chunks = parse_log_text(text, source_id="log-oom")
    assert len(chunks) == 1
    extraction = extract_chunk(chunks[0])
    triples = {(e.source, e.type, e.target): e for e in extraction.edges}
    assert ("token-service", "TRIGGERS", "ERR_TOKEN_TIMEOUT") in triples
    assert ("ERR_REDIS_OOM", "TRIGGERS", "ERR_TOKEN_TIMEOUT") in triples
    assert ("redis-cache", "TRIGGERS", "ERR_REDIS_OOM") in triples
    assert ("token-service", "DEPENDS_ON", "redis-cache") in triples
    cause_edge = triples[("ERR_REDIS_OOM", "TRIGGERS", "ERR_TOKEN_TIMEOUT")]
    assert cause_edge.weight >= 2.0
    assert cause_edge.source_id == "log-oom" and cause_edge.chunk_id == "log-oom#e000"
    assert cause_edge.line_start == 1 and cause_edge.line_end == 1
    assert extraction.nodes["ERR_REDIS_OOM"]["type"] == "ErrorCode"
    assert extraction.nodes["token-service"]["type"] == "Service"
    assert "doc:log-oom" not in extraction.nodes  # logs do not create document anchors


def test_extraction_on_sample_corpus_contains_multi_hop_cascade(sample_engine) -> None:
    graph = sample_engine.graph
    edges = {
        (u, v, data["type"])
        for u, v, _k, data in graph.graph.edges(keys=True, data=True)
    }
    assert ("ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", "TRIGGERS") in edges
    assert ("ERR_TOKEN_TIMEOUT", "ERR_AUTH_503", "TRIGGERS") in edges
    assert ("ERR_AUTH_503", "ERR_CHECKOUT_500", "TRIGGERS") in edges
    assert ("ERR_AUTH_503", "ERR_GATEWAY_502", "TRIGGERS") in edges
    assert ("auth-service", "token-service", "CALLS") in edges
    assert ("token-service", "redis-cache", "DEPENDS_ON") in edges
    assert ("gateway", "POST /v1/checkout", "EXPOSES") in edges
    assert ("checkout-service", "POST /v1/checkout", "EXPOSES") in edges
    # every edge carries provenance
    for _u, _v, _k, data in graph.graph.edges(keys=True, data=True):
        assert data["source_id"] and data["chunk_id"]
        assert data["type"] in {"CALLS", "DEPENDS_ON", "TRIGGERS", "DEFINED_IN", "EXPOSES"}
        assert isinstance(data["line_start"], int) and data["line_start"] >= 1
