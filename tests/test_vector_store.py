"""Offline hashing embedder, pluggable Embedder interface and vector store."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest

from graphrag.embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder, get_embedder
from graphrag.models import Chunk
from graphrag.storage.vector_store import VectorStore

DOC_TEXTS = [
    "redis-cache ran out of memory and token lookups timed out",
    "gateway exposes POST /v1/checkout for customer orders",
    "auth-service validates tokens by calling token-service",
]


def _chunks(texts: Sequence[str], prefix: str = "doc") -> list[Chunk]:
    return [
        Chunk(f"{prefix}-{i}#c000", f"{prefix}-{i}", "T", "doc", text, 1, 1)
        for i, text in enumerate(texts)
    ]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------


def test_hashing_embedder_is_deterministic_normalised_and_fixed_dim() -> None:
    emb = HashingEmbedder(dim=256)
    assert emb.dim == 256
    assert emb.config()["type"] == "hashing" and emb.config()["dim"] == 256
    texts = ["auth-service returns ERR_AUTH_503", "gateway routes /v1/checkout"]
    first = emb.embed_documents(texts)
    second = HashingEmbedder(dim=256).embed_documents(texts)
    assert first.shape == (2, 256) and first.dtype == np.float32
    np.testing.assert_allclose(first, second)  # fully deterministic across instances
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), [1.0, 1.0], atol=1e-5)
    # empty input yields zero vectors, never NaN
    empty = emb.embed_documents([""])
    assert empty.shape == (1, 256) and not np.isnan(empty).any() and float(np.linalg.norm(empty)) == 0.0
    assert emb.embed_documents([]).shape == (0, 256)
    # a query vector is just a batch of one
    np.testing.assert_allclose(emb.embed_query(texts[0]), first[0])
    with pytest.raises(ValueError):
        HashingEmbedder(dim=8)


def test_fitting_idf_changes_representation_and_roundtrips_through_state_dict() -> None:
    unfitted = HashingEmbedder(dim=512, use_idf=True)
    raw = unfitted.embed_documents(DOC_TEXTS)
    assert unfitted.state_dict() == {}

    fitted = HashingEmbedder(dim=512, use_idf=True).fit(DOC_TEXTS)
    assert fitted.fitted and fitted.n_docs == 3
    weighted = fitted.embed_documents(DOC_TEXTS)
    assert not np.allclose(raw, weighted)  # IDF weights were applied
    state = fitted.state_dict()
    assert set(state) == {"idf", "n_docs"} and state["n_docs"] == 3

    restored = HashingEmbedder(dim=512, use_idf=True)
    restored.load_state_dict(state)
    assert restored.fitted and restored.n_docs == 3
    np.testing.assert_allclose(restored.embed_documents(DOC_TEXTS), weighted)
    with pytest.raises(ValueError):
        HashingEmbedder(dim=32, use_idf=True).load_state_dict(state)

    # from_config reproduces the same configuration and vectors
    rebuilt = HashingEmbedder.from_config(fitted.config())
    np.testing.assert_allclose(rebuilt.embed_documents(DOC_TEXTS), raw)  # unfitted vs unfitted


def test_offline_embedding_captures_lexical_and_subword_similarity() -> None:
    emb = HashingEmbedder(dim=1024).fit(DOC_TEXTS)
    timeout = emb.embed_query("timeout")
    assert _cosine(timeout, emb.embed_query("timeouts")) > 0.5  # sub-word n-grams bridge morphology
    assert _cosine(timeout, emb.embed_query("timeout")) > _cosine(timeout, emb.embed_query("checkout"))
    vectors = emb.embed_documents(DOC_TEXTS)
    q = emb.embed_query("token lookup timed out")
    sims = vectors @ q
    assert int(np.argmax(sims)) == 0
    q = emb.embed_query("customer order checkout")
    assert int(np.argmax(vectors @ q)) == 1
    # no content tokens -> zero query -> vector store returns no hits
    assert float(np.linalg.norm(emb.embed_query("the and of"))) == 0.0


def test_embedder_factory_and_invalid_specs() -> None:
    assert isinstance(get_embedder(), HashingEmbedder)
    assert isinstance(get_embedder(None), HashingEmbedder)
    assert isinstance(get_embedder("hashing", dim=64), HashingEmbedder)
    custom = HashingEmbedder(dim=32)
    assert get_embedder(custom) is custom
    with pytest.raises(ValueError):
        get_embedder("does-not-exist")
    if importlib.util.find_spec("sentence_transformers") is None:
        with pytest.raises(ImportError):
            get_embedder("sentence-transformers")
        with pytest.raises(ImportError):
            SentenceTransformerEmbedder()
    else:  # pragma: no cover - optional dependency present
        pytest.skip("sentence-transformers installed; optional download test skipped")


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------


def test_vector_store_cosine_search_ranks_relevant_chunk_first() -> None:
    chunks = _chunks(DOC_TEXTS)
    store = VectorStore(HashingEmbedder(dim=512))
    store.fit(chunks)
    store.add(chunks)
    assert len(store) == 3
    assert store.matrix.shape == (3, 512)
    np.testing.assert_allclose(np.linalg.norm(store.matrix, axis=1), [1.0, 1.0, 1.0], atol=1e-5)

    hits = store.search("token timeout redis memory", top_k=2)
    assert [cid for cid, _ in hits][0] == "doc-0#c000"
    assert all(0.0 <= score <= 1.0001 for _cid, score in hits)
    assert len(hits) == 2
    assert store.search("token timeout redis memory", top_k=10)[0] == hits[0]

    hits = store.search("checkout order", top_k=1)
    assert hits and hits[0][0] == "doc-1#c000"
    assert store.search("the and of", top_k=5) == []
    assert VectorStore(HashingEmbedder(dim=64)).search("anything") == []


def test_vector_store_add_dedupes_remove_and_rebuild() -> None:
    chunks = _chunks(DOC_TEXTS)
    store = VectorStore(HashingEmbedder(dim=256))
    store.fit(chunks)
    store.add(chunks)
    store.add(chunks)  # duplicate chunk IDs are ignored
    assert len(store) == 3 and store.matrix.shape[0] == 3

    store.remove(["doc-1#c000", "unknown-id"])
    assert len(store) == 2 and "doc-1#c000" not in store.chunk_ids
    assert all(cid != "doc-1#c000" for cid, _ in store.search("checkout order", top_k=5))
    assert store.search("checkout order", top_k=1)[0][0] != "doc-1#c000"

    store.remove(store.chunk_ids)
    assert len(store) == 0 and store.matrix.shape == (0, 256)
    assert store.search("token") == []

    store.rebuild(chunks)
    assert len(store) == 3
    assert store.search("token timeout", top_k=1)[0][0] == "doc-0#c000"
    store.clear()
    assert len(store) == 0


def test_vector_store_validates_dimension_and_normalises_third_party_vectors() -> None:
    class ToyEmbedder(Embedder):
        name = "toy"

        def __init__(self, dim: int = 2) -> None:
            self._dim = dim

        @property
        def dim(self) -> int:
            return self._dim

        def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
            # deliberately unnormalised, different scales
            return np.array([[3.0, 4.0][: self._dim] for _ in texts], dtype=np.float32)

        def config(self) -> dict[str, Any]:
            return {"type": "toy", "dim": self._dim}

    toy = ToyEmbedder(2)
    store = VectorStore(toy)
    chunks = _chunks(["a", "b"])
    store.fit(chunks)
    store.add(chunks)
    np.testing.assert_allclose(store.matrix[0], [0.6, 0.8], atol=1e-6)  # rows are L2-normalised by the store
    hits = store.search("anything", top_k=1)
    assert hits[0][0] == "doc-0#c000"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)  # both query and index vectors are unit-normalised

    class WrongDimEmbedder(ToyEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 3), dtype=np.float32)

    bad = VectorStore(WrongDimEmbedder(2))
    with pytest.raises(ValueError):
        bad.add(_chunks(["x"]))

    # replacing the embedder with a mismatched dimension makes queries fail loudly
    store.embedder = HashingEmbedder(dim=32)
    with pytest.raises(ValueError):
        store.search("query")


def test_vector_store_persistence_roundtrip_and_compat_checks(tmp_path: Path) -> None:
    chunks = _chunks(DOC_TEXTS)
    emb = HashingEmbedder(dim=512)
    store = VectorStore(emb)
    store.fit(chunks)
    store.add(chunks)
    store.save(tmp_path)
    assert (tmp_path / "vectors.npz").exists() and (tmp_path / "vectors.json").exists()

    fresh_emb = HashingEmbedder(dim=512)
    loaded = VectorStore(fresh_emb)
    assert loaded.load(tmp_path) is True
    assert loaded.chunk_ids == store.chunk_ids
    assert fresh_emb.fitted and fresh_emb.n_docs == 3  # fitted IDF state was persisted with the matrix
    np.testing.assert_allclose(loaded.matrix, store.matrix)
    original_hits = store.search("token timeout", top_k=3)
    loaded_hits = loaded.search("token timeout", top_k=3)
    assert [cid for cid, _ in loaded_hits] == [cid for cid, _ in original_hits]
    assert [score for _, score in loaded_hits] == pytest.approx([score for _, score in original_hits])

    # incompatible embedder configuration is rejected rather than silently mis-scored
    wrong_dim = VectorStore(HashingEmbedder(dim=256))
    assert wrong_dim.load(tmp_path) is False and len(wrong_dim) == 0
    wrong_type = VectorStore(HashingEmbedder(dim=512, use_idf=False))
    assert wrong_type.load(tmp_path) is False
    # missing files and corrupt/mismatched metadata are rejected cleanly
    assert VectorStore(HashingEmbedder(dim=512)).load(tmp_path / "nope") is False
    (tmp_path / "vectors.json").write_text('{"embedder": {"type": "hashing", "dim": 512}}', encoding="utf-8")
    stale = VectorStore(HashingEmbedder(dim=512))
    assert stale.load(tmp_path) is False  # config differs (missing keys) -> rebuild required
