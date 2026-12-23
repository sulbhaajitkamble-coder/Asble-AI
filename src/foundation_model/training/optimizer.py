"""Optimizer construction (AdamW with decoupled weight decay and parameter groups)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from foundation_model.training.config import OptimizerConfig


def parameter_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Weight decay on matrices only; none on norms, biases, gains and routing biases.

    Tied parameters appear once.  Embeddings are matrices and are decayed (common
    practice for LLM pre-training); exclude them by post-processing the groups if needed.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        (decay if param.dim() >= 2 else no_decay).append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay, "group": "decay"})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "group": "no_decay"})
    return groups


def build_optimizer(model: nn.Module, config: OptimizerConfig) -> torch.optim.Optimizer:
    if config.name != "adamw":
        raise ValueError(f"unsupported optimizer {config.name!r}")
    on_cuda = any(p.is_cuda for p in model.parameters())
    kwargs: dict[str, Any] = {"lr": config.learning_rate, "betas": tuple(config.betas), "eps": config.eps}
    if config.fused and on_cuda:
        kwargs["fused"] = True
    return torch.optim.AdamW(parameter_groups(model, config.weight_decay), **kwargs)
