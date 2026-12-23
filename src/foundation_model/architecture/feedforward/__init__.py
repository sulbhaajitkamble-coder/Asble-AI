"""Feed-forward networks and the factory selecting them from a :class:`ModelConfig`."""

from __future__ import annotations

from torch import nn

from foundation_model.architecture.feedforward.gated_mlp import MLP, GatedMLP
from foundation_model.architecture.feedforward.swiglu import SwiGLU
from foundation_model.core.config import ModelConfig
from foundation_model.core.errors import ConfigError

_GATED_ACTIVATIONS = {"swiglu": "silu", "geglu": "gelu", "reglu": "relu"}


def build_feedforward(config: ModelConfig, intermediate_size: int | None = None) -> nn.Module:
    """Build the configured dense FFN (``intermediate_size`` defaults to the config's)."""
    size = config.intermediate_size if intermediate_size is None else intermediate_size
    ffn = config.ffn
    if ffn.type == "swiglu":
        return SwiGLU(config.hidden_size, size, bias=ffn.bias, dropout=ffn.dropout)
    if ffn.type in _GATED_ACTIVATIONS:
        return GatedMLP(
            config.hidden_size, size, activation=_GATED_ACTIVATIONS[ffn.type], bias=ffn.bias, dropout=ffn.dropout
        )
    if ffn.type == "mlp":
        return MLP(config.hidden_size, size, activation=ffn.activation, bias=ffn.bias, dropout=ffn.dropout)
    raise ConfigError(f"Unknown ffn.type {ffn.type!r}")


__all__ = ["MLP", "GatedMLP", "SwiGLU", "build_feedforward"]
