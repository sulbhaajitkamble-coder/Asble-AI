"""Token embeddings."""

from __future__ import annotations

import torch
from torch import nn

from foundation_model.core.errors import ShapeError, TokenizerInputError


class TokenEmbedding(nn.Module):
    """Vocabulary embedding table with input validation and optional scaling.

    Args:
        vocab_size: number of rows (may exceed the tokenizer vocabulary when padded to a
            hardware-friendly multiple; unused rows are never sampled by the engine).
        hidden_size: embedding dimension ``d``.
        multiplier: constant applied to the embedding output (e.g. ``sqrt(d)``).
        padding_idx: optional row kept at zero with no gradient (rarely needed for LMs).
        validate_inputs: check ids are in range.  This costs one host sync per call and
            turns opaque device-side asserts into clear errors; trainers may disable it.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        multiplier: float = 1.0,
        padding_idx: int | None = None,
        validate_inputs: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.multiplier = multiplier
        self.validate_inputs = validate_inputs
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=padding_idx)

    @property
    def weight(self) -> torch.Tensor:
        return self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ShapeError(f"input_ids must have shape (batch, seq), got {tuple(input_ids.shape)}")
        if input_ids.dtype not in (torch.int64, torch.int32):
            raise ShapeError(f"input_ids must be int64 or int32, got {input_ids.dtype}")
        if self.validate_inputs and input_ids.numel() > 0:
            low, high = int(input_ids.min()), int(input_ids.max())
            if low < 0 or high >= self.vocab_size:
                raise TokenizerInputError(
                    f"token id out of range: observed [{low}, {high}], valid [0, {self.vocab_size - 1}]"
                )
        hidden = self.embedding(input_ids)
        if self.multiplier != 1.0:
            hidden = hidden * self.multiplier
        return hidden

    def extra_repr(self) -> str:
        return f"vocab_size={self.vocab_size}, hidden_size={self.hidden_size}, multiplier={self.multiplier}"
