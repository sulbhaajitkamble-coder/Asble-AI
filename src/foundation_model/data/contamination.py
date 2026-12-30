"""Train/eval contamination checks via long word n-gram overlap.

Follows the common practice (e.g. Brown et al., 2020) of flagging training documents that
share long n-grams (default 13 words) with evaluation examples.  Run it on candidate
training data *before* training, and record the result in the evaluation report.

An evaluation example shorter than the n-gram (a question such as "What is 17 * 23?") cannot
share a 13-word n-gram with anything, so it is matched whole instead: a text contains it when
the example's words appear in it in order, after the same normalisation (Unicode NFKC, case
folding, whitespace).  Examples of fewer than ``min_words`` words are too short to tell apart
from ordinary text; they are counted in ``too_short`` and never matched.

Sharing an n-gram is not the same as containing the example: short templated examples (small
programs built from a few repeated lines) share 13-word runs with other examples of their kind.
A result therefore says, for each example found, the share of its n-grams the text contains and
whether the text contains the whole example word for word.

Shared boilerplate matches everywhere: an instruction that ends every evaluation prompt and
every training prompt makes every record look contaminated.  Index the questions themselves,
without the instructions added around them.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from foundation_model.data.deduplication import normalize_for_dedup


def _words(text: str) -> list[str]:
    normalized = normalize_for_dedup(text)
    return normalized.split(" ") if normalized else []


def _hash(gram: str) -> bytes:
    return hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()


def _ngram_hashes(text: str, n: int) -> set[bytes]:
    words = _words(text)
    return {_hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


@dataclass
class ContaminationResult:
    overlapping_ngrams: int
    total_ngrams: int
    whole_matches: int = 0  # short evaluation examples found whole in the text
    items: frozenset[int] = frozenset()  # positions of the evaluation examples found, in index order
    whole: frozenset[int] = frozenset()  # of those, the examples the text contains whole, word for word
    shares: dict[int, float] = field(default_factory=dict)  # share of each found example's n-grams in the text

    @property
    def overlap_ratio(self) -> float:
        return self.overlapping_ngrams / self.total_ngrams if self.total_ngrams else 0.0

    @property
    def contaminated(self) -> bool:
        return self.overlapping_ngrams > 0 or self.whole_matches > 0

    def found(self, fail_share: float = 0.5) -> frozenset[int]:
        """The examples the text contains whole, or with at least ``fail_share`` of their n-grams."""
        return frozenset(p for p, share in self.shares.items() if p in self.whole or share >= fail_share)


class ContaminationIndex:
    def __init__(self, eval_texts: Iterable[str], *, n: int = 13, min_words: int = 3) -> None:
        if n < 1 or min_words < 1:
            raise ValueError("n and min_words must be at least 1")
        self.n = n
        self.min_words = min_words
        self._ngrams: dict[bytes, list[int]] = {}  # n-gram hash -> examples that contain it
        self._long: dict[int, tuple[str, int]] = {}  # long example -> (normalised text, distinct n-grams)
        self._whole: dict[int, dict[str, list[int]]] = {}  # word count -> example text -> examples
        self._first: dict[int, set[str]] = {}  # word count -> first words of those examples
        self.too_short: list[int] = []
        self.num_eval_texts = 0
        for position, text in enumerate(eval_texts):
            self.num_eval_texts += 1
            words = _words(text)
            if len(words) >= n:
                grams = {_hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}
                for gram in grams:
                    self._ngrams.setdefault(gram, []).append(position)
                self._long[position] = (" ".join(words), len(grams))
            elif len(words) >= min_words:
                self._whole.setdefault(len(words), {}).setdefault(" ".join(words), []).append(position)
                self._first.setdefault(len(words), set()).add(words[0])
            else:
                self.too_short.append(position)

    def check(self, text: str) -> ContaminationResult:
        words = _words(text)
        n = self.n
        grams = {_hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}
        shared: Counter[int] = Counter()
        overlapping = 0
        for gram in grams:
            found = self._ngrams.get(gram)
            if found is not None:
                overlapping += 1
                shared.update(found)
        shares = {position: count / self._long[position][1] for position, count in shared.items()}
        joined = f" {' '.join(words)} "
        contained = {position for position, share in shares.items()
                     if share == 1.0 and f" {self._long[position][0]} " in joined}
        whole: set[int] = set()
        for length, examples in self._whole.items():
            first = self._first[length]
            for i in range(len(words) - length + 1):
                if words[i] in first:
                    found = examples.get(" ".join(words[i : i + length]))
                    if found is not None:
                        whole.update(found)
        shares.update(dict.fromkeys(whole, 1.0))
        return ContaminationResult(overlapping, len(grams), len(whole), frozenset(shares),
                                   frozenset(contained | whole), shares)
