"""Deterministic document-level (or group-level) train/validation/test splits.

Assignment hashes a stable key (document ID, or a group key such as the source URL or
repository), so a document — or every document of a group — lands in exactly one split
regardless of ordering or of how many times the pipeline runs.  This prevents the
leakage that random example-level splitting causes when near-identical documents exist.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping


def assign_split(key: str, fractions: Mapping[str, float], *, salt: str = "fm-split-v1") -> str:
    total = sum(fractions.values())
    if not fractions or abs(total - 1.0) > 1e-6 or any(v < 0 for v in fractions.values()):
        raise ValueError("split fractions must be non-negative and sum to 1")
    digest = hashlib.sha256(f"{salt}\0{key}".encode()).digest()
    point = int.from_bytes(digest[:8], "big") / 2**64
    cumulative = 0.0
    names = sorted(fractions)  # order-independent
    for name in names:
        cumulative += fractions[name]
        if point < cumulative:
            return name
    return names[-1]
