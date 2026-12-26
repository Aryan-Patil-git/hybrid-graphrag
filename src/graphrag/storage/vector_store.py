"""Dense vector index (numpy) backed by a pluggable :class:`Embedder`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

from ..embeddings import Embedder
from ..models import Chunk


class VectorStore:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunk_ids: list[str] = []
        self.matrix: np.ndarray = np.zeros((0, embedder.dim), dtype=np.float32)
        self.fitted = False

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def clear(self) -> None:
        self.chunk_ids = []
        self.matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self.fitted = False

    def fit(self, chunks: Iterable[Chunk]) -> None:
        """Fit the embedder (e.g. hashed TF-IDF statistics) on chunk texts."""
        texts = [c.text for c in chunks]
        self.embedder.fit(texts)
        self.fitted = True

    def add(self, chunks: Iterable[Chunk]) -> None:
        chunks = [c for c in chunks if c.chunk_id not in self.chunk_ids]
        if not chunks:
            return
        vectors = np.asarray(self.embedder.embed_documents([c.text for c in chunks]), dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[1] != self.embedder.dim:
            raise ValueError(f"Embedder returned dim {vectors.shape[1]}, expected {self.embedder.dim}")
        # ensure L2 normalisation even for third-party embedders
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms
        self.matrix = np.vstack([self.matrix, vectors]).astype(np.float32) if len(self.chunk_ids) else vectors.astype(np.float32)
        self.chunk_ids.extend(c.chunk_id for c in chunks)

    def remove(self, chunk_ids: Iterable[str]) -> None:
        drop = set(chunk_ids)
        if not drop or not self.chunk_ids:
            return
        keep = [i for i, cid in enumerate(self.chunk_ids) if cid not in drop]
        self.chunk_ids = [self.chunk_ids[i] for i in keep]
        self.matrix = self.matrix[keep] if keep else np.zeros((0, self.embedder.dim), dtype=np.float32)

    def rebuild(self, chunks: Iterable[Chunk]) -> None:
        chunks = list(chunks)
        self.clear()
        self.fit(chunks)
        self.add(chunks)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Cosine similarity search (vectors are L2-normalised, so dot product)."""
        if not self.chunk_ids or self.matrix.size == 0:
            return []
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32).reshape(-1)
        if q.shape[0] != self.matrix.shape[1]:
            raise ValueError(
                f"Query dim {q.shape[0]} does not match index dim {self.matrix.shape[1]}; rebuild the index"
            )
        norm = float(np.linalg.norm(q))
        if norm == 0:
            return []
        q = q / norm
        sims = self.matrix @ q
        order = sorted(range(len(self.chunk_ids)), key=lambda i: (-float(sims[i]), self.chunk_ids[i]))
        out: list[tuple[str, float]] = []
        for i in order[:top_k]:
            score = float(sims[i])
            if score > 0:
                out.append((self.chunk_ids[i], score))
        return out

    # -- persistence --------------------------------------------------------
    def save(self, directory: Union[str, Path]) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {"vectors": self.matrix}
        scalars: dict[str, object] = {}
        for key, value in self.embedder.state_dict().items():
            if isinstance(value, np.ndarray):
                arrays[f"state__{key}"] = value
            else:
                scalars[key] = value
        np.savez_compressed(directory / "vectors.npz", **arrays)
        meta = {
            "version": 1,
            "chunk_ids": self.chunk_ids,
            "embedder": self.embedder.config(),
            "fitted": self.fitted,
            "state_scalars": scalars,
            "state_arrays": [k[len("state__"):] for k in arrays if k.startswith("state__")],
            "shape": list(self.matrix.shape),
        }
        (directory / "vectors.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def load(self, directory: Union[str, Path]) -> bool:
        """Load a persisted index. Returns ``False`` if missing or incompatible."""
        directory = Path(directory)
        meta_path = directory / "vectors.json"
        npz_path = directory / "vectors.npz"
        if not meta_path.exists() or not npz_path.exists():
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_cfg = meta.get("embedder", {})
        current_cfg = self.embedder.config()
        if saved_cfg.get("type") != current_cfg.get("type") or int(saved_cfg.get("dim", -1)) != int(current_cfg.get("dim", -2)):
            return False
        if saved_cfg != current_cfg:
            return False
        with np.load(npz_path) as data:
            matrix = np.asarray(data["vectors"], dtype=np.float32)
            state: dict[str, object] = dict(meta.get("state_scalars", {}))
            for key in meta.get("state_arrays", []):
                state[key] = np.asarray(data[f"state__{key}"])
        chunk_ids = list(meta.get("chunk_ids", []))
        if matrix.ndim != 2 or matrix.shape[0] != len(chunk_ids) or matrix.shape[1] != self.embedder.dim:
            return False
        self.matrix = matrix
        self.chunk_ids = chunk_ids
        self.fitted = bool(meta.get("fitted", False))
        if state:
            self.embedder.load_state_dict(state)
        return True
