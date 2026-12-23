"""Exact and near-duplicate detection.

* Exact: SHA-256 of whitespace/case-normalized text.
* Near: MinHash signatures (Broder, 1997) over word 5-gram shingles with LSH banding;
  candidate pairs are confirmed by the estimated Jaccard similarity.

Pure Python + NumPy, deterministic (fixed seeds, blake2b hashing).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

_MERSENNE = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1
_SPACE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    return _SPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def exact_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def shingles(text: str, n: int = 5) -> set[int]:
    words = normalize_for_dedup(text).split(" ")
    if len(words) < n:
        grams = [" ".join(words)] if words and words[0] else []
    else:
        grams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    return {int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little") for g in grams}


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 1, shingle_size: int = 5) -> None:
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.shingle_size = shingle_size
        self.a = rng.integers(1, _MERSENNE, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _MERSENNE, size=num_perm, dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        values = np.fromiter(shingles(text, self.shingle_size), dtype=np.uint64)
        sig = np.full(self.num_perm, _MAX_HASH, dtype=np.uint64)
        # Universal hashing (a*x + b) mod p with uint64 wrap-around, as in datasketch;
        # processed in blocks to bound memory for very long documents.
        with np.errstate(over="ignore"):
            for start in range(0, values.size, 4096):
                block = values[start : start + 4096]
                hashed = (np.outer(self.a, block) + self.b[:, None]) % np.uint64(_MERSENNE)
                sig = np.minimum(sig, (hashed & np.uint64(_MAX_HASH)).min(axis=1))
        return sig


def estimated_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(sig_a == sig_b))


@dataclass
class DedupReport:
    kept: list[int] = field(default_factory=list)
    exact_duplicates: dict[int, int] = field(default_factory=dict)  # index -> index it duplicates
    near_duplicates: dict[int, tuple[int, float]] = field(default_factory=dict)

    @property
    def removed(self) -> int:
        return len(self.exact_duplicates) + len(self.near_duplicates)


class NearDuplicateIndex:
    """LSH index: ``bands * rows == num_perm``; threshold applies to estimated Jaccard."""

    def __init__(self, hasher: MinHasher | None = None, *, bands: int = 16, threshold: float = 0.8) -> None:
        self.hasher = hasher or MinHasher()
        if self.hasher.num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.bands, self.rows = bands, self.hasher.num_perm // bands
        self.threshold = threshold
        self._buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
        self._signatures: dict[int, np.ndarray] = {}

    def query(self, signature: np.ndarray) -> tuple[int, float] | None:
        best: tuple[int, float] | None = None
        seen: set[int] = set()
        for band in range(self.bands):
            key = (band, signature[band * self.rows : (band + 1) * self.rows].tobytes())
            for other in self._buckets.get(key, ()):
                if other in seen:
                    continue
                seen.add(other)
                score = estimated_jaccard(signature, self._signatures[other])
                if score >= self.threshold and (best is None or score > best[1]):
                    best = (other, score)
        return best

    def add(self, key: int, signature: np.ndarray) -> None:
        self._signatures[key] = signature
        for band in range(self.bands):
            self._buckets[(band, signature[band * self.rows : (band + 1) * self.rows].tobytes())].append(key)


def deduplicate(texts: Sequence[str] | Iterable[str], *, near: bool = True, threshold: float = 0.8) -> DedupReport:
    """Keep the first occurrence of each exact / near-duplicate cluster."""
    report = DedupReport()
    exact_seen: dict[str, int] = {}
    index = NearDuplicateIndex(threshold=threshold) if near else None
    for i, text in enumerate(texts):
        digest = exact_hash(text)
        if digest in exact_seen:
            report.exact_duplicates[i] = exact_seen[digest]
            continue
        exact_seen[digest] = i
        if index is not None:
            signature = index.hasher.signature(text)
            match = index.query(signature)
            if match is not None:
                report.near_duplicates[i] = match
                continue
            index.add(i, signature)
        report.kept.append(i)
    return report
