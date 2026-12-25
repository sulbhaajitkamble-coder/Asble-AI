"""Decoding configuration (torch-free)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from foundation_model.core.config import from_dict, to_plain
from foundation_model.core.errors import ConfigError

MAX_STOP_SEQUENCES = 16
MAX_STOP_SEQUENCE_CHARS = 256


@dataclass
class GenerationConfig:
    """Controls autoregressive decoding.

    Greedy decoding is used when ``do_sample`` is false or ``temperature == 0``.
    ``top_k=0``, ``top_p=1.0`` and ``min_p=0.0`` disable the respective filters.
    ``repetition_penalty`` (CTRL-style, > 1 discourages repeats) applies to prompt and
    generated tokens; ``presence_penalty`` / ``frequency_penalty`` (OpenAI-style additive
    penalties) apply to generated tokens only.
    """

    max_new_tokens: int = 128
    min_new_tokens: int = 0
    do_sample: bool = True
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop_sequences: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    stop_on_eos: bool = True
    seed: int | None = None
    skip_special_tokens: bool = True
    return_logprobs: bool = False
    max_time_seconds: float | None = None
    # JSON output mode: the answer can only be one JSON object, and it ends when the object closes
    # (generation/json_mode.py).  It may differ between rows of one batch.
    json_object: bool = False

    @property
    def greedy(self) -> bool:
        return not self.do_sample or self.temperature == 0.0

    def validate(self) -> GenerationConfig:
        if self.max_new_tokens < 0:
            raise ConfigError("max_new_tokens must be >= 0")
        if not 0 <= self.min_new_tokens <= max(self.max_new_tokens, 0):
            raise ConfigError("min_new_tokens must be in [0, max_new_tokens]")
        if self.temperature < 0:
            raise ConfigError("temperature must be >= 0")
        if self.top_k < 0:
            raise ConfigError("top_k must be >= 0 (0 disables)")
        if not 0.0 < self.top_p <= 1.0:
            raise ConfigError("top_p must be in (0, 1]")
        if not 0.0 <= self.min_p < 1.0:
            raise ConfigError("min_p must be in [0, 1)")
        if self.repetition_penalty <= 0:
            raise ConfigError("repetition_penalty must be > 0 (1.0 disables)")
        for name in ("presence_penalty", "frequency_penalty"):
            if not -2.0 <= getattr(self, name) <= 2.0:
                raise ConfigError(f"{name} must be in [-2, 2]")
        if len(self.stop_sequences) > MAX_STOP_SEQUENCES:
            raise ConfigError(f"at most {MAX_STOP_SEQUENCES} stop sequences are allowed")
        for stop in self.stop_sequences:
            if not stop or len(stop) > MAX_STOP_SEQUENCE_CHARS:
                raise ConfigError(f"stop sequences must be 1..{MAX_STOP_SEQUENCE_CHARS} characters")
        if any(t < 0 for t in self.stop_token_ids):
            raise ConfigError("stop_token_ids must be non-negative")
        if self.seed is not None and not 0 <= self.seed < 2**63:
            raise ConfigError("seed must be in [0, 2**63)")
        if self.max_time_seconds is not None and self.max_time_seconds <= 0:
            raise ConfigError("max_time_seconds must be > 0")
        return self

    def batch_key(self) -> tuple[Any, ...]:
        """Settings that must be identical for requests decoded together in one batch.

        ``max_new_tokens``, ``stop_sequences``, ``seed``, ``skip_special_tokens``,
        ``return_logprobs`` and ``json_object`` may differ between rows.
        """
        return (
            self.greedy,
            None if self.greedy else (self.temperature, self.top_k, self.top_p, self.min_p),
            self.repetition_penalty,
            self.presence_penalty,
            self.frequency_penalty,
            self.min_new_tokens,
            tuple(sorted(set(self.stop_token_ids))),
            self.stop_on_eos,
            self.max_time_seconds,
        )

    def updated(self, **changes: Any) -> GenerationConfig:
        """Copy with ``changes`` applied (``None`` values are ignored) and validated."""
        return replace(self, **{k: v for k, v in changes.items() if v is not None}).validate()

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GenerationConfig:
        return from_dict(cls, data).validate()
