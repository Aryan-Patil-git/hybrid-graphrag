"""Pluggable embedding interface with a fully offline default.

``HashingEmbedder`` is a deterministic hashed TF-IDF embedder over word tokens,
word bigrams and character n-grams. It needs no model download, no network and
no training, yet captures sub-word similarity (``timeout`` ~ ``timeouts``) and
identifier structure (``ERR_AUTH_503`` ~ ``auth 503``).

Swap in ``SentenceTransformerEmbedder`` (requires ``sentence-transformers``) for
neural embeddings without touching the retrieval code.
"""
from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Iterable, Sequence, Union

import numpy as np

from .text_utils import content_tokens

_EMBED_MAX_CHARS = 20000


class Embedder(ABC):
    """Interface implemented by all embedders."""

    name: str = "base"

    @property
    @abstractmethod
    def dim(self) -> int: ...

    def fit(self, texts: Sequence[str]) -> "Embedder":
        """Optional corpus-fitting step (e.g. IDF statistics). Returns self."""
        return self

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(n, dim)`` float32 array of L2-normalised vectors."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    @abstractmethod
    def config(self) -> dict[str, Any]:
        """JSON-serialisable description used to validate persisted indexes."""

    def state_dict(self) -> dict[str, Any]:
        """Optional fitted state (numpy arrays / scalars) persisted with the index."""
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore fitted state saved by :meth:`state_dict`."""
        return None


class HashingEmbedder(Embedder):
    """Deterministic, offline hashed TF-IDF embedder (feature hashing trick)."""

    name = "hashing"

    def __init__(
        self,
        dim: int = 1024,
        char_ngrams: tuple[int, int] = (3, 5),
        word_bigrams: bool = True,
        use_idf: bool = True,
    ) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self._dim = int(dim)
        self.char_ngrams = (int(char_ngrams[0]), int(char_ngrams[1]))
        self.word_bigrams = bool(word_bigrams)
        self.use_idf = bool(use_idf)
        self.idf = np.ones(self._dim, dtype=np.float32)
        self.fitted = False
        self.n_docs = 0

    @property
    def dim(self) -> int:
        return self._dim

    # -- feature extraction -------------------------------------------------
    def _features(self, text: str) -> Counter[str]:
        text = (text or "")[:_EMBED_MAX_CHARS]
        tokens = content_tokens(text)
        feats: Counter[str] = Counter()
        lo, hi = self.char_ngrams
        for tok in tokens:
            feats[f"w:{tok}"] += 1
            if hi > 0 and len(tok) <= 64:
                wrapped = f"^{tok}$"
                for n in range(max(1, lo), hi + 1):
                    if len(wrapped) < n:
                        break
                    for i in range(len(wrapped) - n + 1):
                        feats[f"c:{wrapped[i:i + n]}"] += 1
        if self.word_bigrams:
            for a, b in zip(tokens, tokens[1:]):
                feats[f"b:{a}_{b}"] += 1
        return feats

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        idx = value % self._dim
        sign = 1.0 if (value >> 63) & 1 else -1.0
        return idx, sign

    # -- fitting / encoding -------------------------------------------------
    def fit(self, texts: Sequence[str]) -> "HashingEmbedder":
        if not self.use_idf:
            self.fitted = True
            return self
        df = np.zeros(self._dim, dtype=np.float32)
        n = 0
        for text in texts:
            n += 1
            buckets = {self._bucket(f)[0] for f in self._features(text)}
            for b in buckets:
                df[b] += 1.0
        self.n_docs = n
        if n > 0:
            self.idf = (np.log((1.0 + n) / (1.0 + df)) + 1.0).astype(np.float32)
        else:
            self.idf = np.ones(self._dim, dtype=np.float32)
        self.fitted = True
        return self

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        counts = self._features(text)
        if not counts:
            return vec
        use_idf = self.use_idf and self.fitted
        for feature, tf in counts.items():
            idx, sign = self._bucket(feature)
            weight = (1.0 + math.log(tf)) * (float(self.idf[idx]) if use_idf else 1.0)
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def config(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "dim": self._dim,
            "char_ngrams": list(self.char_ngrams),
            "word_bigrams": self.word_bigrams,
            "use_idf": self.use_idf,
        }

    def state_dict(self) -> dict[str, Any]:
        if not self.fitted:
            return {}
        return {"idf": self.idf.copy(), "n_docs": self.n_docs}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "idf" in state:
            idf = np.asarray(state["idf"], dtype=np.float32).reshape(-1)
            if idf.shape[0] != self._dim:
                raise ValueError("Persisted idf has wrong dimension")
            self.idf = idf
            self.n_docs = int(state.get("n_docs", 0))
            self.fitted = True

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "HashingEmbedder":
        return cls(
            dim=int(cfg.get("dim", 1024)),
            char_ngrams=tuple(cfg.get("char_ngrams", (3, 5))),  # type: ignore[arg-type]
            word_bigrams=bool(cfg.get("word_bigrams", True)),
            use_idf=bool(cfg.get("use_idf", True)),
        )


class SentenceTransformerEmbedder(Embedder):
    """Optional neural embedder. Requires the ``sentence-transformers`` package.

    The model is loaded lazily at construction time; nothing in the default
    installation or test-suite touches this class.
    """

    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "sentence-transformers is not installed. Install it with "
                "`pip install sentence-transformers` or keep using the offline hashing embedder."
            ) from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)  # pragma: no cover
        self._dim = int(self.model.get_sentence_embedding_dimension())  # pragma: no cover

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vectors = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def config(self) -> dict[str, Any]:
        return {"type": self.name, "model": self.model_name, "dim": self._dim}


def get_embedder(spec: Union[str, Embedder, None] = "hashing", **kwargs: Any) -> Embedder:
    """Factory: ``"hashing"`` (default, offline) or ``"sentence-transformers"``."""
    if spec is None:
        spec = "hashing"
    if isinstance(spec, Embedder):
        return spec
    key = str(spec).lower()
    if key in ("hashing", "hashed", "local", "hashing-tfidf"):
        char_ngrams = kwargs.pop("char_ngrams", (3, 5))
        return HashingEmbedder(char_ngrams=tuple(char_ngrams), **kwargs)
    if key in ("sentence-transformers", "sentence_transformers", "st", "neural"):
        return SentenceTransformerEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder {spec!r}; use 'hashing' or 'sentence-transformers'")
