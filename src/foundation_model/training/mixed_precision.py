"""Mixed-precision policy for training.

* ``fp32`` — everything in float32.
* ``bf16`` — float32 master weights, bfloat16 autocast for matmuls; no loss scaling.
* ``fp16`` — float32 master weights, float16 autocast, dynamic loss scaling (GradScaler).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

import torch

from foundation_model.core.precision import is_dtype_supported


@dataclass(frozen=True)
class PrecisionPlan:
    name: str
    compute_dtype: torch.dtype
    use_grad_scaler: bool

    @property
    def autocast_enabled(self) -> bool:
        return self.compute_dtype != torch.float32


def make_precision_plan(name: str, device: torch.device) -> PrecisionPlan:
    if name == "fp32":
        return PrecisionPlan("fp32", torch.float32, False)
    if name == "bf16":
        if not is_dtype_supported(torch.bfloat16, device):
            raise RuntimeError(f"bf16 is not supported on {device}; use precision: fp32")
        return PrecisionPlan("bf16", torch.bfloat16, False)
    if name == "fp16":
        if device.type != "cuda":
            raise RuntimeError("fp16 mixed precision with loss scaling requires CUDA; use bf16 or fp32")
        return PrecisionPlan("fp16", torch.float16, True)
    raise ValueError(f"unknown precision {name!r}")


@contextlib.contextmanager
def autocast(plan: PrecisionPlan, device: torch.device) -> Iterator[None]:
    if not plan.autocast_enabled:
        yield
        return
    with torch.autocast(device_type=device.type, dtype=plan.compute_dtype):
        yield


def make_grad_scaler(plan: PrecisionPlan, device: torch.device) -> torch.amp.GradScaler | None:
    if not plan.use_grad_scaler:
        return None
    return torch.amp.GradScaler(device.type)
