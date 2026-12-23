"""Weight initialization for the decoder-only Transformer.

Scheme (configurable through :class:`~foundation_model.core.config.InitConfig`):

* Linear and embedding weights ~ truncated N(0, std^2) (``normal``) or
  N(0, 2 / (5 d)) (``small_init``, Nguyen & Salazar 2019).
* Residual output projections (attention ``o_proj`` and FFN ``down_proj``) use
  ``std / sqrt(2 * num_layers)`` when ``residual_scaling='depth'``.
* Biases are zero; normalization weights are one; tied parameters are initialised once.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:  # pragma: no cover
    from foundation_model.core.config import ModelConfig

RESIDUAL_PROJECTION_ATTR = "_fm_residual_projection"


def mark_residual_projection(module: nn.Linear) -> nn.Linear:
    """Tag a linear layer that writes into the residual stream."""
    setattr(module, RESIDUAL_PROJECTION_ATTR, True)
    return module


def is_residual_projection(module: nn.Module) -> bool:
    return bool(getattr(module, RESIDUAL_PROJECTION_ATTR, False))


def base_std(config: ModelConfig) -> float:
    if config.init.method == "small_init":
        return math.sqrt(2.0 / (5.0 * config.hidden_size))
    return config.init.std


def residual_std(config: ModelConfig) -> float:
    std = base_std(config)
    if config.init.residual_scaling == "depth":
        return std / math.sqrt(2.0 * config.num_layers)
    return std


def _normal_(tensor: torch.Tensor, std: float, truncation: float) -> None:
    if truncation > 0:
        nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-truncation * std, b=truncation * std)
    else:
        nn.init.normal_(tensor, mean=0.0, std=std)


@contextlib.contextmanager
def seeded_rng(seed: int, device: torch.device | None = None) -> Iterator[None]:
    """Run the block with RNGs seeded by ``seed``, then restore the caller's RNG state.

    The CPU generator is always forked; the generator of ``device`` is forked too when it is
    a CUDA device, so seeded construction never perturbs the caller's random streams.
    """
    devices: list[int] = []
    if device is not None and device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


@torch.no_grad()
def initialize_weights(model: nn.Module, config: ModelConfig, seed: int | None = None) -> None:
    """Initialise every parameter of ``model`` in place.

    When ``seed`` is given the RNG is forked (see :func:`seeded_rng`), so initialization is
    reproducible and does not perturb the caller's random state.
    """
    if seed is None:
        _initialize(model, config)
        return
    first = next(iter(model.parameters()), None)
    with seeded_rng(seed, first.device if first is not None else None):
        _initialize(model, config)


def _initialize(model: nn.Module, config: ModelConfig) -> None:
    """Initialise parameters, then (re)compute deterministic buffers.

    Leaf modules that own raw parameters (normalization layers) expose ``reset_parameters``;
    modules with derived buffers (rotary frequencies, router balancing bias) expose
    ``reset_buffers``.  Buffers must be recomputed after ``Module.to_empty`` (meta-device
    construction), which leaves them uninitialised.
    """
    std = base_std(config)
    emb_std = config.init.embedding_std or std
    res_std = residual_std(config)
    trunc = config.init.truncation
    done: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            if id(module.weight) not in done:
                _normal_(module.weight, emb_std, trunc)
                if module.padding_idx is not None:
                    module.weight[module.padding_idx].zero_()
                done.add(id(module.weight))
        elif isinstance(module, nn.Linear):
            if id(module.weight) not in done:  # a tied output head shares the embedding tensor
                _normal_(module.weight, res_std if is_residual_projection(module) else std, trunc)
                done.add(id(module.weight))
            if module.bias is not None and id(module.bias) not in done:
                nn.init.zeros_(module.bias)
                done.add(id(module.bias))
        elif module is not model and callable(reset := getattr(module, "reset_parameters", None)):
            reset()
    reset_buffers(model)


@torch.no_grad()
def reset_buffers(model: nn.Module) -> None:
    """Recompute deterministic buffers of every sub-module that defines ``reset_buffers``."""
    for module in model.modules():
        if module is not model and callable(reset := getattr(module, "reset_buffers", None)):
            reset()
