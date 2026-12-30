"""Gated and conventional position-wise feed-forward networks.

Gated MLP (Shazeer, 2020): ``down( act(x W_gate) * (x W_up) )``.  The gate and up projections
are fused into one matrix ``gate_up_proj`` with output layout ``[gate | up]``.
Conventional MLP: ``down( act(x W_up) )``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from foundation_model.architecture.cpu_math import Linear
from foundation_model.core.errors import ShapeError
from foundation_model.core.initialization import mark_residual_projection

ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "silu": F.silu,
    "gelu": F.gelu,
    "gelu_tanh": functools.partial(F.gelu, approximate="tanh"),
    "relu": F.relu,
}


def get_activation(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    try:
        return ACTIVATIONS[name]
    except KeyError:
        raise ValueError(f"Unknown activation {name!r}; available: {sorted(ACTIVATIONS)}") from None


class GatedMLP(nn.Module):
    """Gated feed-forward network (SwiGLU / GeGLU / ReGLU depending on ``activation``)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        activation: str = "silu",
        bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.activation_name = activation
        self.act = get_activation(activation)
        self.gate_up_proj = Linear(hidden_size, 2 * intermediate_size, bias=bias)
        self.down_proj = mark_residual_projection(Linear(intermediate_size, hidden_size, bias=bias))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.hidden_size:
            raise ShapeError(f"FFN expected last dim {self.hidden_size}, got {tuple(x.shape)}")
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(self.dropout(self.act(gate) * up))

    def extra_repr(self) -> str:
        return f"hidden={self.hidden_size}, intermediate={self.intermediate_size}, activation={self.activation_name}"


class MLP(nn.Module):
    """Conventional two-layer feed-forward network ``down(act(up(x)))``."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        activation: str = "gelu",
        bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.activation_name = activation
        self.act = get_activation(activation)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = mark_residual_projection(Linear(intermediate_size, hidden_size, bias=bias))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.hidden_size:
            raise ShapeError(f"FFN expected last dim {self.hidden_size}, got {tuple(x.shape)}")
        return self.down_proj(self.dropout(self.act(self.up_proj(x))))

    def extra_repr(self) -> str:
        return f"hidden={self.hidden_size}, intermediate={self.intermediate_size}, activation={self.activation_name}"
