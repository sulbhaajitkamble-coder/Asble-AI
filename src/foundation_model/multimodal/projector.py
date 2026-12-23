"""Projection of encoder features into the language model's embedding space.

Real tensor code (tested on synthetic tensors).  It is untrained and unused by the
text-only model; it exists so a future encoder can be connected without architectural
changes.
"""

from __future__ import annotations

import torch
from torch import nn

from foundation_model.core.errors import ShapeError


class MultimodalProjector(nn.Module):
    """Two-layer MLP ``d_enc -> hidden -> hidden`` (LLaVA-style connector)."""

    def __init__(self, encoder_dim: int, hidden_size: int, *, intermediate_size: int | None = None) -> None:
        super().__init__()
        inner = intermediate_size or hidden_size
        self.fc1 = nn.Linear(encoder_dim, inner)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(inner, hidden_size)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self.fc1.in_features:
            raise ShapeError(f"expected encoder features of size {self.fc1.in_features}, got {tuple(features.shape)}")
        return self.fc2(self.act(self.fc1(features)))


def splice_modality_embeddings(
    text_embeddings: torch.Tensor, placeholder_mask: torch.Tensor, modality_embeddings: torch.Tensor
) -> torch.Tensor:
    """Replace placeholder-token embeddings with modality embeddings, in order.

    ``text_embeddings``: ``(B, T, d)``; ``placeholder_mask``: ``(B, T)`` bool;
    ``modality_embeddings``: ``(N, d)`` where ``N == placeholder_mask.sum()``.
    Returns a new tensor (inputs are not modified); feed it as ``inputs_embeds``.
    """
    if text_embeddings.dim() != 3 or placeholder_mask.shape != text_embeddings.shape[:2]:
        raise ShapeError("text_embeddings must be (B, T, d) and placeholder_mask (B, T)")
    count = int(placeholder_mask.sum())
    if modality_embeddings.shape != (count, text_embeddings.shape[-1]):
        raise ShapeError(f"need {count} modality embeddings of size {text_embeddings.shape[-1]}, got {tuple(modality_embeddings.shape)}")
    out = text_embeddings.clone()
    out[placeholder_mask] = modality_embeddings.to(out.dtype)
    return out
