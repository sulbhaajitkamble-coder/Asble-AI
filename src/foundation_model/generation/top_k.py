"""Top-k filtering (Fan et al., 2018)."""

from __future__ import annotations

import torch

from foundation_model.generation.processors import NEG_INF, DecodingState, LogitsProcessor


class TopKProcessor(LogitsProcessor):
    """Keep the ``k`` highest-scoring tokens per row (ties at the boundary are kept)."""

    def __init__(self, k: int) -> None:
        if k < 1:
            raise ValueError("top_k must be >= 1")
        self.k = k

    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:
        k = min(self.k, scores.shape[-1])
        if k == scores.shape[-1]:
            return scores
        threshold = torch.topk(scores, k, dim=-1).values[..., -1:]
        return scores.masked_fill(scores < threshold, NEG_INF)
