"""Core infrastructure: configuration, registries, devices, precision, initialization.

Only torch-free modules are re-exported here.  ``device``, ``precision`` and
``initialization`` import torch and must be imported explicitly.
"""

from __future__ import annotations

from foundation_model.core.config import (
    AttentionConfig,
    FeedForwardConfig,
    InitConfig,
    ModelConfig,
    MoEConfig,
    NormConfig,
    OutputConfig,
    RoPEConfig,
    RoPEScalingConfig,
    load_model_config,
)
from foundation_model.core.errors import ConfigError, FoundationModelError
from foundation_model.core.flags import SafetyFlags

__all__ = [
    "AttentionConfig",
    "ConfigError",
    "FeedForwardConfig",
    "FoundationModelError",
    "InitConfig",
    "MoEConfig",
    "ModelConfig",
    "NormConfig",
    "OutputConfig",
    "RoPEConfig",
    "RoPEScalingConfig",
    "SafetyFlags",
    "load_model_config",
]
