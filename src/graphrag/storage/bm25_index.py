"""Okapi BM25 index with identifier-aware tokenisation and JSON persistence.

Formula (per query term, summed and weighted by query-term weight):

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score(d, q) = sum_t qw(t) * idf(t) * tf(t,d) * (k1 + 1)
                  / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

Error codes and service identifiers receive an extra query-side weight
(``identifier_boost``) so exact keyword lookup stays sharp.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

from ..models import Chunk
from ..text_utils import content_tokens, is_identifier_token


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75, identifier_boost: float = 2.0) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.identifier_boost = float(identifier_boost)
        self.doc_ids: list[str] = []
        self.doc_len: dict[str, int] = {}
        self.total_len: int = 0
        self.postings: dict[str, dict[str, int]] = {}
        self.df: dict[str, int] = {}

    # -- construction -------------------------------------------------------
    def clear(self) -> None:
        self.doc_ids = []
        self.doc_len = {}
        self.total_len = 0
        self.postings = {}
        self.df = {}

    def add(self, chunks: Iterable[Chunk]) -> None:
        for chunk in chunks:
            if chunk.chunk_id in self.doc_len:
                self.remove([chunk.chunk_id])
            tokens = content_tokens(chunk.text)
            counts = Counter(tokens)
            self.doc_ids.append(chunk.chunk_id)
            self.doc_len[chunk.chunk_id] = len(tokens)
            self.total_len += len(tokens)
            for term, tf in counts.items():
                self.postings.setdefault(term, {})[chunk.chunk_id] = tf
                self.df[term] = self.df.get(term, 0) + 1

    def remove(self, chunk_ids: Iterable[str]) -> None:
        for cid in chunk_ids:
            if cid not in self.doc_len:
                continue
            self.total_len -= self.doc_len.pop(cid)
            self.doc_ids = [d for d in self.doc_ids if d != cid]
            for term in list(self.postings.keys()):
                if cid in self.postings[term]:
                    del self.postings[term][cid]
                    self.df[term] -= 1
                    if not self.postings[term]:
                        del self.postings[term]
                        self.df.pop(term, None)

    def rebuild(self, chunks: Iterable[Chunk]) -> None:
        self.clear()
        self.add(chunks)

    def __len__(self) -> int:
        return len(self.doc_ids)

    @property
    def avgdl(self) -> float:
        n = len(self.doc_ids)
        return (self.total_len / n) if n else 0.0

    # -- scoring ------------------------------------------------------------
    def idf(self, term: str) -> float:
        n = len(self.doc_ids)
        df = self.df.get(term, 0)
        if n == 0 or df == 0:
            return 0.0
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def query_weights(self, query: str, boost_terms: Optional[Sequence[str]] = None) -> dict[str, float]:
        weights: dict[str, float] = {}
        for tok in content_tokens(query):
            w = self.identifier_boost if is_identifier_token(tok) else 1.0
            weights[tok] = max(weights.get(tok, 0.0), w)
        for term in boost_terms or []:
            for tok in content_tokens(term):
                weights[tok] = weights.get(tok, 0.0) + 1.0
        return weights

    def search(
        self,
        query: str,
        top_k: int = 10,
        boost_terms: Optional[Sequence[str]] = None,
    ) -> list[tuple[str, float]]:
        """Return ``[(chunk_id, score), ...]`` sorted by descending score."""
        n = len(self.doc_ids)
        if n == 0:
            return []
        avgdl = self.avgdl or 1.0
        weights = self.query_weights(query, boost_terms)
        scores: dict[str, float] = {}
        k1, b = self.k1, self.b
        for term, qw in weights.items():
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf(term)
            for cid, tf in posting.items():
                dl = self.doc_len.get(cid, 0)
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                if denom <= 0:
                    continue
                scores[cid] = scores.get(cid, 0.0) + qw * idf * (tf * (k1 + 1.0) / denom)
        ranked = sorted(((cid, s) for cid, s in scores.items() if s > 0), key=lambda kv: (-kv[1], kv[0]))
        return [(cid, float(s)) for cid, s in ranked[:top_k]]

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "k1": self.k1,
            "b": self.b,
            "identifier_boost": self.identifier_boost,
            "doc_ids": self.doc_ids,
            "doc_len": self.doc_len,
            "postings": self.postings,
        }

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BM25Index":
        idx = cls(
            k1=float(payload.get("k1", 1.5)),
            b=float(payload.get("b", 0.75)),
            identifier_boost=float(payload.get("identifier_boost", 2.0)),
        )
        idx.doc_ids = list(payload.get("doc_ids", []))
        idx.doc_len = {str(k): int(v) for k, v in payload.get("doc_len", {}).items()}
        idx.total_len = sum(idx.doc_len.values())
        idx.postings = {
            str(term): {str(cid): int(tf) for cid, tf in posting.items()}
            for term, posting in payload.get("postings", {}).items()
        }
        idx.df = {term: len(posting) for term, posting in idx.postings.items() if posting}
        return idx

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BM25Index":
        path = Path(path)
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
