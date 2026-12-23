"""Root-mean-square layer normalization (Zhang & Sennrich, 2019)."""

from __future__ import annotations

import torch
from torch import nn

from foundation_model.core.errors import ShapeError


class RMSNorm(nn.Module):
    """``y = x / sqrt(mean(x^2) + eps) * weight``.

    The statistic is computed in at least float32 (float64 inputs stay float64), which keeps
    fp16/bf16 activations from overflowing in ``x^2`` and from losing precision in the mean;
    the result is cast back to the input dtype.
    """

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError("RMSNorm dim must be >= 1")
        if eps <= 0:
            raise ValueError("RMSNorm eps must be > 0")
        self.dim = dim
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def reset_parameters(self) -> None:
        if self.weight is not None:
            nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.dim:
            raise ShapeError(f"RMSNorm expected last dimension {self.dim}, got shape {tuple(x.shape)}")
        input_dtype = x.dtype
        compute = torch.promote_types(input_dtype, torch.float32)
        hidden = x.to(compute)
        hidden = hidden * torch.rsqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if self.weight is not None:
            hidden = hidden * self.weight.to(compute)
        return hidden.to(input_dtype)

    def extra_repr(self) -> str:
        return f"{self.dim}, eps={self.eps}, affine={self.weight is not None}"
