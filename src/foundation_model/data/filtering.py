"""Heuristic document-quality filters (language-agnostic, Unicode-aware).

Inspired by the Gopher rules (Rae et al., 2021) and C4 heuristics, but expressed with
Unicode categories so Devanagari (Hindi/Marathi) and other scripts are not penalized for
combining vowel signs.  Thresholds are configurable and should be tuned per corpus.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class QualityFilterConfig:
    min_chars: int = 50
    max_chars: int = 1_000_000
    min_words: int = 5
    min_word_char_ratio: float = 0.5  # letters/marks/digits over non-space characters
    max_duplicate_line_ratio: float = 0.3
    max_top_ngram_ratio: float = 0.2  # share of the most common word 3-gram
    max_mean_word_length: float = 20.0
    max_line_length: int = 10_000
    max_replacement_char_ratio: float = 0.01  # U+FFFD (decoding damage)


@dataclass
class FilterDecision:
    keep: bool
    reasons: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def text_statistics(text: str) -> dict[str, Any]:
    non_space = [c for c in text if not c.isspace()]
    wordish = sum(1 for c in non_space if unicodedata.category(c)[0] in "LMN")
    words = text.split()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line_counts = Counter(lines)
    duplicate_lines = sum(n for n in line_counts.values() if n > 1)
    trigrams = Counter(tuple(words[i : i + 3]) for i in range(max(len(words) - 2, 0)))
    top = trigrams.most_common(1)[0][1] if trigrams else 0
    return {
        "chars": len(text),
        "words": len(words),
        "word_char_ratio": wordish / len(non_space) if non_space else 0.0,
        "duplicate_line_ratio": duplicate_lines / len(lines) if lines else 0.0,
        "top_trigram_ratio": top / max(len(words) - 2, 1) if trigrams else 0.0,
        "mean_word_length": sum(len(w) for w in words) / len(words) if words else 0.0,
        "max_line_length": max((len(line) for line in text.splitlines()), default=0),
        "replacement_char_ratio": text.count("\ufffd") / len(text) if text else 0.0,
    }


class QualityFilter:
    def __init__(self, config: QualityFilterConfig | None = None) -> None:
        self.config = config or QualityFilterConfig()

    def check(self, text: str) -> FilterDecision:
        c = self.config
        s = text_statistics(text)
        reasons = []
        if s["chars"] < c.min_chars:
            reasons.append("too_short")
        if s["chars"] > c.max_chars:
            reasons.append("too_long")
        if s["words"] < c.min_words:
            reasons.append("too_few_words")
        if s["word_char_ratio"] < c.min_word_char_ratio:
            reasons.append("low_word_char_ratio")
        if s["duplicate_line_ratio"] > c.max_duplicate_line_ratio:
            reasons.append("repeated_lines")
        if s["top_trigram_ratio"] > c.max_top_ngram_ratio and s["words"] >= 20:
            reasons.append("repetitive_ngrams")
        if s["mean_word_length"] > c.max_mean_word_length:
            reasons.append("long_words")
        if s["max_line_length"] > c.max_line_length:
            reasons.append("long_line")
        if s["replacement_char_ratio"] > c.max_replacement_char_ratio:
            reasons.append("decoding_damage")
        return FilterDecision(not reasons, reasons, s)
