"""Train/eval contamination checks via long word n-gram overlap.

Follows the common practice (e.g. Brown et al., 2020) of flagging training documents that
share long n-grams (default 13 words) with evaluation examples.  Run it on candidate
training data *before* training, and record the result in the evaluation report.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

from foundation_model.data.deduplication import normalize_for_dedup


def _ngram_hashes(text: str, n: int) -> set[bytes]:
    words = normalize_for_dedup(text).split(" ")
    return {
        hashlib.blake2b(" ".join(words[i : i + n]).encode("utf-8"), digest_size=8).digest()
        for i in range(len(words) - n + 1)
    }


@dataclass
class ContaminationResult:
    overlapping_ngrams: int
    total_ngrams: int

    @property
    def overlap_ratio(self) -> float:
        return self.overlapping_ngrams / self.total_ngrams if self.total_ngrams else 0.0

    @property
    def contaminated(self) -> bool:
        return self.overlapping_ngrams > 0


class ContaminationIndex:
    def __init__(self, eval_texts: Iterable[str], *, n: int = 13) -> None:
        self.n = n
        self._ngrams: set[bytes] = set()
        self.num_eval_texts = 0
        for text in eval_texts:
            self._ngrams |= _ngram_hashes(text, n)
            self.num_eval_texts += 1

    def check(self, text: str) -> ContaminationResult:
        grams = _ngram_hashes(text, self.n)
        return ContaminationResult(len(grams & self._ngrams), len(grams))
