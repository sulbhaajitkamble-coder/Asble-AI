"""Logits processors: composable transformations of next-token scores.

Every processor maps ``(scores (B, V) float32, state) -> scores``.  ``state`` carries the
per-row token history the penalties need.  Filters set excluded entries to ``-inf``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

NEG_INF = float("-inf")


@dataclass
class DecodingState:
    """Token statistics maintained incrementally during decoding.

    ``seen``: ``(B, V)`` bool — token occurs in prompt or generated text (repetition penalty).
    ``generated_counts``: ``(B, V)`` int32 — occurrences among *generated* tokens.
    ``num_generated``: tokens generated so far (same for every row).
    """

    seen: torch.Tensor | None
    generated_counts: torch.Tensor | None
    num_generated: int = 0

    @classmethod
    def create(
        cls,
        prompts: Sequence[Sequence[int]],
        vocab_size: int,
        device: torch.device,
        *,
        track_seen: bool,
        track_counts: bool,
    ) -> DecodingState:
        seen = counts = None
        if track_seen:
            seen = torch.zeros(len(prompts), vocab_size, dtype=torch.bool, device=device)
            for row, prompt in enumerate(prompts):
                if prompt:
                    seen[row, torch.as_tensor(list(prompt), dtype=torch.long, device=device)] = True
        if track_counts:
            counts = torch.zeros(len(prompts), vocab_size, dtype=torch.int32, device=device)
        return cls(seen=seen, generated_counts=counts)

    def update(self, next_tokens: torch.Tensor) -> None:
        index = next_tokens.view(-1, 1)
        if self.seen is not None:
            self.seen.scatter_(1, index, True)
        if self.generated_counts is not None:
            self.generated_counts.scatter_add_(1, index, torch.ones_like(index, dtype=torch.int32))
        self.num_generated += 1


class LogitsProcessor:
    """Base class; subclasses override :meth:`__call__`."""

    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


class LogitsProcessorList(list[LogitsProcessor]):
    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:
        for processor in self:
            scores = processor(scores, state)
        return scores


class SuppressTokensProcessor(LogitsProcessor):
    """Forbid a fixed set of token IDs (non-generatable specials, padded vocabulary rows)."""

    def __init__(self, token_ids: Iterable[int], vocab_size: int, device: torch.device) -> None:
        ids = sorted({int(t) for t in token_ids if 0 <= int(t) < vocab_size})
        self.mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        if ids:
            self.mask[torch.tensor(ids, dtype=torch.long, device=device)] = True

    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:
        return scores.masked_fill(self.mask, NEG_INF)


class MinNewTokensProcessor(LogitsProcessor):
    """Forbid stop tokens until ``min_new_tokens`` tokens have been generated."""

    def __init__(self, min_new_tokens: int, stop_ids: Iterable[int], vocab_size: int, device: torch.device) -> None:
        self.min_new_tokens = min_new_tokens
        self.suppress = SuppressTokensProcessor(stop_ids, vocab_size, device)

    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:
        if state.num_generated < self.min_new_tokens:
            return self.suppress(scores, state)
        return scores


class PresenceFrequencyPenaltyProcessor(LogitsProcessor):
    """``score -= presence * [count > 0] + frequency * count`` over generated tokens."""

    def __init__(self, presence: float, frequency: float) -> None:
        self.presence = presence
        self.frequency = frequency

    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:
        counts = state.generated_counts
        if counts is None:
            return scores
        counts_f = counts.to(scores.dtype)
        return scores - self.presence * (counts_f > 0).to(scores.dtype) - self.frequency * counts_f
