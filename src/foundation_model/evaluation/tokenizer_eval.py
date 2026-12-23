"""Tokenizer evaluation: compression and exact round-trip on caller-supplied text."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from foundation_model.tokenizer.interface import BaseTokenizer

#: Small built-in sample for software checks (NOT a benchmark corpus).
SMOKE_SAMPLES: dict[str, str] = {
    "english": "The committee will review the proposal next week.",
    "indian_english": "Kindly do the needful and revert by EOD; the meeting is preponed to 10 am.",
    "hindi": "भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं।",
    "marathi": "महाराष्ट्राची राजधानी मुंबई आहे आणि पुणे हे शिक्षणाचे केंद्र आहे.",
    "code": "def add(a: int, b: int) -> int:\n    return a + b\n",
    "json": '{"name": "Asha", "age": 31, "tags": ["a", "b"]}',
    "math": "∫₀¹ x² dx = 1/3, and e^{iπ} + 1 = 0",
    "emoji": "Great job! 🎉👍🏽 See you soon 😊",
}


@dataclass
class TokenizerEvalResult:
    name: str
    texts: int
    bytes: int
    tokens: int
    words: int
    roundtrip_failures: int
    per_sample: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def bytes_per_token(self) -> float:
        return self.bytes / self.tokens if self.tokens else 0.0

    @property
    def tokens_per_word(self) -> float:
        return self.tokens / self.words if self.words else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "texts": self.texts,
            "bytes": self.bytes,
            "tokens": self.tokens,
            "bytes_per_token": round(self.bytes_per_token, 4),
            "tokens_per_word": round(self.tokens_per_word, 4),
            "roundtrip_failures": self.roundtrip_failures,
            "per_sample": self.per_sample,
        }


def evaluate_tokenizer(tokenizer: BaseTokenizer, samples: dict[str, str] | Sequence[str]) -> TokenizerEvalResult:
    items = samples.items() if isinstance(samples, dict) else ((str(i), t) for i, t in enumerate(samples))
    total_bytes = total_tokens = total_words = failures = count = 0
    per_sample = {}
    for key, text in items:
        ids = tokenizer.encode(text, add_bos=False, add_eos=False)
        ok = tokenizer.decode(ids) == text
        n_bytes = len(text.encode("utf-8"))
        total_bytes += n_bytes
        total_tokens += len(ids)
        total_words += len(text.split())
        failures += 0 if ok else 1
        count += 1
        per_sample[key] = {"bytes": n_bytes, "tokens": len(ids), "roundtrip": ok}
    return TokenizerEvalResult(getattr(tokenizer, "name", type(tokenizer).__name__), count, total_bytes, total_tokens, total_words, failures, per_sample)
