"""NetworkX graph store: typed directed edges, k-hop paths, persistence."""
from __future__ import annotations

import json
from pathlib import Path

from graphrag.ingestion.entity_extract import EdgeSpec, ExtractionResult
from graphrag.storage.graph_store import GraphStore


def _build_store() -> GraphStore:
    store = GraphStore()
    store.add_node("redis-cache", "Service")
    store.add_node("ERR_REDIS_OOM", "ErrorCode")
    store.add_edge("ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", "TRIGGERS", "doc-redis", "doc-redis#c001", 18, 18, None, "ERR_REDIS_OOM causes ERR_TOKEN_TIMEOUT", 2.0)
    store.add_edge("ERR_TOKEN_TIMEOUT", "ERR_AUTH_503", "TRIGGERS", "doc-auth", "doc-auth#c002", 31, 31, None, "ERR_TOKEN_TIMEOUT causes ERR_AUTH_503", 2.0)
    store.add_edge("ERR_AUTH_503", "ERR_CHECKOUT_500", "TRIGGERS", "doc-auth", "doc-auth#c002", 33, 33, None, "ERR_AUTH_503 causes ERR_CHECKOUT_500", 2.0)
    store.add_edge("checkout-service", "auth-service", "CALLS", "doc-checkout", "doc-checkout#c000", 6, 6)
    store.add_edge("checkout-service", "auth-service", "DEPENDS_ON", "doc-checkout", "doc-checkout#c001", 7, 7)
    store.add_edge("auth-service", "doc-auth", "DEFINED_IN", "doc-auth", "doc-auth#c002", 1, 1)
    return store


def test_nodes_and_parallel_typed_edges_are_supported() -> None:
    store = _build_store()
    # MultiDiGraph: CALLS and DEPENDS_ON between the same pair coexist
    assert store.graph.number_of_edges("checkout-service", "auth-service") == 2
    types = {d["type"] for _u, _v, d in store.graph.edges(data=True) if _u == "checkout-service" and _v == "auth-service"}
    assert types == {"CALLS", "DEPENDS_ON"}
    assert store.get_node("redis-cache")["type"] == "Service"
    assert store.nodes_by_type("ErrorCode") == ["ERR_AUTH_503", "ERR_CHECKOUT_500", "ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT"]

    # adding the same (source, target, type, source_id, chunk_id) merges provenance
    key = store.add_edge("ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", "TRIGGERS", "doc-redis", "doc-redis#c001", 18, 18, None, "longer evidence text here " * 3, 1.0)
    edge = store.graph.edges["ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", key]
    assert edge["weight"] == 2.0  # max weight wins
    assert edge["evidence"].startswith("longer evidence text here")
    # a shorter duplicate never overwrites richer evidence
    store.add_edge("ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", "TRIGGERS", "doc-redis", "doc-redis#c001", 18, 18, None, "tiny", 0.5)
    assert store.graph.edges["ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", key]["evidence"].startswith("longer evidence text here")
    assert store.graph.number_of_edges("ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT") == 1


def test_find_nodes_exact_case_insensitive_and_api_paths() -> None:
    store = _build_store()
    assert store.find_nodes("ERR_AUTH_503") == ["ERR_AUTH_503"]
    assert store.find_nodes("err_auth_503") == ["ERR_AUTH_503"]
    assert store.find_nodes("checkout-service") == ["checkout-service"]
    assert store.find_nodes("checkout") == []  # no substring matching on arbitrary words

    store.add_edge("auth-service", "POST /v1/auth/validate", "EXPOSES", "doc-auth", "doc-auth#c000", 10, 10)
    store.add_edge("auth-service", "ANY /v1/health", "EXPOSES", "doc-auth", "doc-auth#c000", 11, 11)
    store.add_edge("bank-gateway", "redis-cache", "DEPENDS_ON", "doc-bank", "doc-bank#c000", 1, 1)
    assert store.find_nodes("/v1/auth/validate") == ["POST /v1/auth/validate"]
    assert store.find_nodes("ANY /v1/auth/validate") == ["POST /v1/auth/validate"]
    assert store.find_nodes("GET /v1/health") == ["ANY /v1/health"]
    assert store.find_nodes("POST /v1/health") == ["ANY /v1/health"]
    assert store.find_nodes("gateway") == []  # gateway must not match bank-gateway
    assert store.find_nodes("") == []


def test_k_hop_discovers_causal_chain_walking_edges_backwards() -> None:
    store = _build_store()
    paths = store.k_hop(["ERR_CHECKOUT_500"], hops=3, max_branch=20)
    chain_text = "ERR_REDIS_OOM -[TRIGGERS]-> ERR_TOKEN_TIMEOUT -[TRIGGERS]-> ERR_AUTH_503 -[TRIGGERS]-> ERR_CHECKOUT_500"
    chain = next((p for p in paths if p.text == chain_text), None)
    assert chain is not None, [p.text for p in paths]
    assert chain.hops == 3
    assert chain.seed == "ERR_CHECKOUT_500"
    # traversal order is symptom -> root cause, edges keep original direction + reversed flag
    assert chain.nodes == ["ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", "ERR_AUTH_503", "ERR_CHECKOUT_500"]
    assert [(e["source"], e["type"], e["target"], e["reversed"]) for e in chain.edges] == [
        ("ERR_AUTH_503", "TRIGGERS", "ERR_CHECKOUT_500", True),
        ("ERR_TOKEN_TIMEOUT", "TRIGGERS", "ERR_AUTH_503", True),
        ("ERR_REDIS_OOM", "TRIGGERS", "ERR_TOKEN_TIMEOUT", True),
    ]
    # every traversed edge carries its source chunk / line provenance
    assert all(e["chunk_id"] and e["line_start"] for e in chain.edges)
    # path text is rendered in the natural causal direction (not symptom-first)
    assert chain.text.index("ERR_REDIS_OOM") < chain.text.index("ERR_CHECKOUT_500")
    # DEFINED_IN document anchors are never traversed
    assert not any("doc-auth" in p.nodes for p in paths)
    assert not any(any(e["type"] == "DEFINED_IN" for e in p.edges) for p in paths)


def test_k_hop_respects_hop_limit_and_cycle_protection() -> None:
    store = _build_store()
    one_hop = store.k_hop(["ERR_AUTH_503"], hops=1, max_branch=20)
    assert one_hop and all(p.hops == 1 for p in one_hop)
    assert {p.text for p in one_hop} >= {
        "ERR_AUTH_503 -[TRIGGERS]-> ERR_CHECKOUT_500",
        "ERR_TOKEN_TIMEOUT -[TRIGGERS]-> ERR_AUTH_503",
    }
    assert store.k_hop(["ERR_AUTH_503"], hops=0) == []

    # cycle A -> B -> A must not produce a path that revisits A
    cyc = GraphStore()
    cyc.add_edge("A", "B", "TRIGGERS", "doc-1", "c1", 1, 1)
    cyc.add_edge("B", "A", "TRIGGERS", "doc-1", "c2", 2, 2)
    paths = cyc.k_hop(["A"], hops=4, max_branch=10)
    assert all(len(set(p.nodes)) == len(p.nodes) for p in paths)
    assert max(p.hops for p in paths) == 1


def test_k_hop_seed_resolution_and_any_api_node() -> None:
    store = _build_store()
    store.add_edge("auth-service", "POST /v1/auth/validate", "EXPOSES", "doc-auth", "doc-auth#c000", 10, 10)
    paths = store.k_hop(["/v1/auth/validate"], hops=1)
    assert any("POST /v1/auth/validate" in p.nodes for p in paths)
    assert store.k_hop(["does-not-exist"], hops=2) == []


def test_provenance_on_extraction_and_stats() -> None:
    store = GraphStore()
    ex = ExtractionResult()
    ex.add_node("EDGE_ONLY_SERVICE", "Service")
    ex.add_edge(EdgeSpec("alpha-service", "beta-service", "CALLS", "doc-x", "doc-x#c000", 4, 5, 2, "alpha-service calls beta-service", 1.5))
    assert store.add_extraction(ex) == 1
    u, v, edge = next(iter(store.graph.edges(data=True)))
    assert (u, v) == ("alpha-service", "beta-service")
    assert edge["source_id"] == "doc-x" and edge["chunk_id"] == "doc-x#c000"
    assert (edge["line_start"], edge["line_end"], edge["page"], edge["weight"]) == (4, 5, 2, 1.5)
    assert store.get_node("alpha-service")["type"] == "Service"
    assert store.get_node("EDGE_ONLY_SERVICE")["type"] == "Service"
    stats = store.stats()
    assert stats["nodes"] == 3 and stats["edges"] == 1
    assert stats["edge_types"] == {"CALLS": 1}
    assert stats["sources"] == ["doc-x"]


def test_save_load_roundtrip_and_remove_source(tmp_path: Path) -> None:
    store = _build_store()
    path = tmp_path / "graph.json"
    store.save(path)
    loaded = GraphStore.load(path)
    assert loaded.stats()["nodes"] == store.stats()["nodes"]
    assert loaded.stats()["edges"] == store.stats()["edges"]
    assert loaded.graph.number_of_edges("checkout-service", "auth-service") == 2
    rec = loaded.graph.edges["ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT", next(iter(loaded.graph.get_edge_data("ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT")))]
    assert rec["source_id"] == "doc-redis" and rec["chunk_id"] == "doc-redis#c001" and rec["line_start"] == 18
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert {"nodes", "edges"} <= set(payload)

    loaded.remove_source("doc-checkout")
    remaining = loaded.stats()
    assert ("checkout-service", "auth-service") not in {(u, v) for u, v, _d in loaded.graph.edges(data=True)}
    assert remaining["edges"] == store.stats()["edges"] - 2
    # checkout-service and doc anchors are cleaned up when no edges remain
    assert not loaded.has_node("checkout-service")
    assert not loaded.has_node("doc:doc-redis")
    assert loaded.has_node("ERR_AUTH_503")  # still used by other sources

    # save -> reload is stable and missing files yield an empty store
    loaded.save(tmp_path / "graph2.json")
    assert GraphStore.load(tmp_path / "graph2.json").stats()["edges"] == remaining["edges"]
    assert GraphStore.load(tmp_path / "missing.json").stats()["nodes"] == 0


def test_to_dict_filter_and_document_json_format(tmp_path: Path) -> None:
    store = _build_store()
    view = store.to_dict(node_type="ErrorCode")
    assert {n["id"] for n in view["nodes"]} == {"ERR_AUTH_503", "ERR_CHECKOUT_500", "ERR_REDIS_OOM", "ERR_TOKEN_TIMEOUT"}
    assert all(n["type"] == "ErrorCode" for n in view["nodes"])
    assert all({"source", "target", "key", "type", "source_id", "chunk_id", "line_start"} <= set(e) for e in view["edges"])
