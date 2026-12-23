"""Nucleus (top-p) filtering (Holtzman et al., 2020) and min-p filtering."""

from __future__ import annotations

import torch

from foundation_model.generation.processors import NEG_INF, DecodingState, LogitsProcessor


class TopPProcessor(LogitsProcessor):
    """Keep the smallest set of most-probable tokens whose total probability is >= ``p``.

    The most probable token is always kept, so the distribution never becomes empty.
    """

    def __init__(self, p: float) -> None:
        if not 0.0 < p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        self.p = p

    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:
        if self.p >= 1.0:
            return scores
        sorted_scores, sorted_idx = torch.sort(scores, dim=-1, descending=True)
        probs = torch.softmax(sorted_scores, dim=-1)
        mass_before = torch.cumsum(probs, dim=-1) - probs
        remove_sorted = mass_before >= self.p
        remove_sorted[..., 0] = False
        remove = torch.zeros_like(remove_sorted).scatter(-1, sorted_idx, remove_sorted)
        return scores.masked_fill(remove, NEG_INF)


class MinPProcessor(LogitsProcessor):
    """Remove tokens whose probability is below ``min_p`` times the top probability."""

    def __init__(self, min_p: float) -> None:
        if not 0.0 <= min_p < 1.0:
            raise ValueError("min_p must be in [0, 1)")
        self.min_p = min_p

    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:
        if self.min_p == 0.0:
            return scores
        probs = torch.softmax(scores, dim=-1)
        threshold = probs.max(dim=-1, keepdim=True).values * self.min_p
        return scores.masked_fill(probs < threshold, NEG_INF)
