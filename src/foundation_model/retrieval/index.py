"""Retrieval indexes: BM25 (lexical), a hashing-embedding vector index, and hybrid fusion.

``HashingEmbedder`` maps character n-grams to a fixed-size vector with signed feature
hashing.  It needs no trained weights and is fully deterministic, but it is **lexical**
(surface-form similarity), not semantic.  A learned embedding model can be plugged in via
the :class:`Embedder` protocol once one exists.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from foundation_model.retrieval.documents import Chunk

_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize_for_search(text: str) -> list[str]:
    """Lower-cased word tokens (Unicode-aware: works for Devanagari, Latin, CJK runs ...)."""
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    rank: int
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "source": self.chunk.source,
            "start": self.chunk.start,
            "end": self.chunk.end,
            "score": round(self.score, 6),
            "rank": self.rank,
            "method": self.method,
            "text": self.chunk.text,
        }


class BM25Index:
    """Okapi BM25 (Robertson & Zaragoza, 2009) over chunk texts."""

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.doc_terms = [Counter(tokenize_for_search(c.text)) for c in self.chunks]
        self.doc_len = [sum(t.values()) for t in self.doc_terms]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        df: Counter[str] = Counter()
        for terms in self.doc_terms:
            df.update(terms.keys())
        n = len(self.chunks)
        self.idf = {term: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        terms = tokenize_for_search(query)
        scores = []
        for i, doc in enumerate(self.doc_terms):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if not tf:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avg_len or 1.0))
                score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / norm
            if score > 0:
                scores.append((score, i))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [SearchHit(self.chunks[i], s, r + 1, "bm25") for r, (s, i) in enumerate(scores[:top_k])]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing of character n-grams, L2-normalized (deterministic)."""

    def __init__(self, dim: int = 512, ngram_range: tuple[int, int] = (3, 5)) -> None:
        if dim < 8 or ngram_range[0] < 1 or ngram_range[0] > ngram_range[1]:
            raise ValueError("invalid HashingEmbedder settings")
        self.dim = dim
        self.ngram_range = ngram_range

    def _features(self, text: str) -> Counter[str]:
        normalized = " " + " ".join(tokenize_for_search(text)) + " "
        grams: Counter[str] = Counter()
        lo, hi = self.ngram_range
        for n in range(lo, hi + 1):
            for i in range(max(len(normalized) - n + 1, 0)):
                grams[normalized[i : i + n]] += 1
        return grams

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for gram, count in self._features(text).items():
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                value = int.from_bytes(digest, "little")
                index, sign = value % self.dim, 1.0 if (value >> 63) & 1 else -1.0
                out[row, index] += sign * (1.0 + math.log(count))
            norm = float(np.linalg.norm(out[row]))
            if norm > 0:
                out[row] /= norm
        return out


class VectorIndex:
    """Exact cosine-similarity search over embedded chunks."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.matrix = embedder.embed([c.text for c in self.chunks]) if self.chunks else np.zeros((0, embedder.dim), np.float32)

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if not self.chunks:
            return []
        q = self.embedder.embed([query])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [SearchHit(self.chunks[i], float(scores[i]), r + 1, "vector") for r, i in enumerate(order) if scores[i] > 0]


class HybridRetriever:
    """Reciprocal-rank fusion (Cormack et al., 2009) of BM25 and vector rankings."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder | None = None, *, rrf_k: int = 60) -> None:
        self.bm25 = BM25Index(chunks)
        self.vector = VectorIndex(chunks, embedder or HashingEmbedder())
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        depth = max(top_k * 4, 20)
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for hits in (self.bm25.search(query, depth), self.vector.search(query, depth)):
            for hit in hits:
                fused[hit.chunk.chunk_id] = fused.get(hit.chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + hit.rank)
                by_id[hit.chunk.chunk_id] = hit.chunk
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [SearchHit(by_id[cid], score, r + 1, "hybrid") for r, (cid, score) in enumerate(ranked)]
