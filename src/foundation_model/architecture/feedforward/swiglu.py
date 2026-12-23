"""SwiGLU feed-forward network: ``down( SiLU(x W_gate) * (x W_up) )`` (Shazeer, 2020)."""

from __future__ import annotations

from foundation_model.architecture.feedforward.gated_mlp import GatedMLP


class SwiGLU(GatedMLP):
    """Gated MLP with the SiLU (swish) activation — the default FFN of this project."""

    def __init__(self, hidden_size: int, intermediate_size: int, *, bias: bool = False, dropout: float = 0.0) -> None:
        super().__init__(hidden_size, intermediate_size, activation="silu", bias=bias, dropout=dropout)
