"""Distributed training helpers (DDP / FSDP2) — PARTIALLY IMPLEMENTED.

The code paths exist but have **not been executed**: no multi-device hardware is available
in the development environment, and distributed runs are additionally gated by
``DISTRIBUTED_TRAINING_ENABLED`` and the approval gate.  Treat them as untested.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from foundation_model.training.config import DistributedConfig


@dataclass(frozen=True)
class DistributedContext:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @classmethod
    def from_env(cls) -> DistributedContext:
        return cls(
            rank=int(os.environ.get("RANK", "0")),
            local_rank=int(os.environ.get("LOCAL_RANK", "0")),
            world_size=int(os.environ.get("WORLD_SIZE", "1")),
        )


def init_process_group(config: DistributedConfig, context: DistributedContext) -> None:
    """Initialize ``torch.distributed`` (only called by an approved trainer)."""
    if not context.enabled:
        return
    import torch.distributed as dist

    if context.world_size != config.world_size:
        raise RuntimeError(f"WORLD_SIZE={context.world_size} but the config expects {config.world_size}")
    if not dist.is_initialized():
        dist.init_process_group(backend=config.backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(context.local_rank)


def wrap_model(model: nn.Module, config: DistributedConfig, context: DistributedContext) -> Any:
    if not context.enabled or config.strategy == "none":
        return model
    if config.strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel

        device_ids = [context.local_rank] if torch.cuda.is_available() else None
        return DistributedDataParallel(model, device_ids=device_ids)
    if config.strategy == "fsdp2":
        try:
            from torch.distributed.fsdp import fully_shard
        except ImportError as exc:  # pragma: no cover - depends on torch version
            raise RuntimeError("FSDP2 (torch.distributed.fsdp.fully_shard) needs a newer PyTorch") from exc
        inner = getattr(model, "model", None)
        for layer in getattr(inner, "layers", []):
            fully_shard(layer)
        fully_shard(model)
        return model
    raise ValueError(f"unknown distributed strategy {config.strategy!r}")


def all_reduce_mean(value: torch.Tensor, context: DistributedContext) -> torch.Tensor:
    if not context.enabled:
        return value
    import torch.distributed as dist

    out = value.detach().clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM)
    return out / context.world_size
