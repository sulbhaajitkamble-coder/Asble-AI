"""Layer normalization (Ba et al., 2016) computed in float32."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from foundation_model.core.errors import ShapeError


class LayerNorm(nn.Module):
    """LayerNorm with optional bias; statistics are computed in at least float32 for stability."""

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError("LayerNorm dim must be >= 1")
        if eps <= 0:
            raise ValueError("LayerNorm eps must be > 0")
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        if bias:
            self.bias = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("bias", None)

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.dim:
            raise ShapeError(f"LayerNorm expected last dimension {self.dim}, got shape {tuple(x.shape)}")
        compute = torch.promote_types(x.dtype, torch.float32)
        bias = self.bias.to(compute) if self.bias is not None else None
        out = F.layer_norm(x.to(compute), (self.dim,), self.weight.to(compute), bias, self.eps)
        return out.to(x.dtype)

    def extra_repr(self) -> str:
        return f"{self.dim}, eps={self.eps}, bias={self.bias is not None}"
