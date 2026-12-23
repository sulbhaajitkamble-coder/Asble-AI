"""Query/key normalization (QK-norm).

Normalizing queries and keys per head (Henry et al., 2020; Dehghani et al., 2023) bounds the
attention logits and is a widely used stabilizer for large-scale and low-precision training.
QK-norm is always an RMSNorm over ``head_dim`` with separate learnable weights for q and k,
applied *before* rotary embeddings.
"""

from __future__ import annotations

import torch
from torch import nn

from foundation_model.architecture.normalization.rmsnorm import RMSNorm


class QKNorm(nn.Module):
    """Per-head RMSNorm of queries and keys (shapes ``(B, H, T, D)``)."""

    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q_norm(q), self.k_norm(k)
