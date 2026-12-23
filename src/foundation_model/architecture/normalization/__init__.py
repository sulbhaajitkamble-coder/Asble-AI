"""Normalization layers and their registry."""

from __future__ import annotations

from torch import nn

from foundation_model.architecture.normalization.layernorm import LayerNorm
from foundation_model.architecture.normalization.rmsnorm import RMSNorm
from foundation_model.core.config import ModelConfig
from foundation_model.core.registry import Registry

NORM_REGISTRY: Registry[type[nn.Module]] = Registry("normalization layer")
NORM_REGISTRY.register("rmsnorm", RMSNorm)
NORM_REGISTRY.register("layernorm", LayerNorm)


def build_norm(config: ModelConfig, dim: int | None = None) -> nn.Module:
    """Instantiate the configured normalization layer over ``dim`` (default hidden size)."""
    size = config.hidden_size if dim is None else dim
    if config.norm.type == "rmsnorm":
        return RMSNorm(size, eps=config.norm.eps)
    return LayerNorm(size, eps=config.norm.eps, bias=config.norm.bias)


__all__ = ["NORM_REGISTRY", "LayerNorm", "RMSNorm", "build_norm"]
