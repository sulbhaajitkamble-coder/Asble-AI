"""Residual connections."""

from __future__ import annotations

import torch
from torch import nn

from foundation_model.core.errors import ShapeError


class Residual(nn.Module):
    """``residual + scale * dropout(update)`` with an explicit shape check.

    Keeping the addition in a module (rather than an inline ``+``) gives one place to add
    residual scaling, dropout and hooks for inspection, and makes the data flow explicit.
    """

    def __init__(self, dropout: float = 0.0, scale: float = 1.0) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.scale = scale
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, residual: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        if residual.shape != update.shape:
            raise ShapeError(f"residual shape {tuple(residual.shape)} != update shape {tuple(update.shape)}")
        update = self.dropout(update)
        if self.scale != 1.0:
            update = update * self.scale
        return residual + update

    def extra_repr(self) -> str:
        return f"scale={self.scale}"
