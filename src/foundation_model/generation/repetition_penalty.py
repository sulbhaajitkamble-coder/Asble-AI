"""CTRL-style repetition penalty (Keskar et al., 2019)."""

from __future__ import annotations

import torch

from foundation_model.generation.processors import DecodingState, LogitsProcessor


class RepetitionPenaltyProcessor(LogitsProcessor):
    """For tokens already present in the sequence: positive scores are divided by
    ``penalty`` and negative scores multiplied by it (``penalty > 1`` discourages repeats)."""

    def __init__(self, penalty: float) -> None:
        if penalty <= 0:
            raise ValueError("repetition penalty must be > 0")
        self.penalty = penalty

    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:
        if state.seen is None or self.penalty == 1.0:
            return scores
        penalized = torch.where(scores > 0, scores / self.penalty, scores * self.penalty)
        return torch.where(state.seen, penalized, scores)
