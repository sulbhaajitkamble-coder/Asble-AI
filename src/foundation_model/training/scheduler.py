"""Learning-rate schedules.

:func:`lr_multiplier` is a pure function (testable without an optimizer); every schedule
has linear warmup from 0 and then:

* ``cosine`` — cosine decay to ``min_lr_ratio``;
* ``linear`` — linear decay to ``min_lr_ratio``;
* ``constant`` — flat at 1.0;
* ``wsd`` — warmup-stable-decay (Hägele et al., 2024): flat, then linear decay to
  ``min_lr_ratio`` over the last ``decay_fraction`` of training.
"""

from __future__ import annotations

import math

import torch

from foundation_model.training.config import SchedulerConfig


def lr_multiplier(step: int, total_steps: int, config: SchedulerConfig) -> float:
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    step = max(0, min(step, total_steps))
    warmup = min(config.warmup_steps, total_steps)
    if warmup and step < warmup:
        return (step + 1) / warmup
    floor = config.min_lr_ratio
    if config.type == "constant":
        return 1.0
    decay_steps = max(total_steps - warmup, 1)
    progress = (step - warmup) / decay_steps
    if config.type == "cosine":
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    if config.type == "linear":
        return floor + (1 - floor) * (1 - min(progress, 1.0))
    if config.type == "wsd":
        decay_start = total_steps - max(round(config.decay_fraction * total_steps), 1)
        if step < decay_start:
            return 1.0
        frac = (step - decay_start) / max(total_steps - decay_start, 1)
        return floor + (1 - floor) * (1 - min(frac, 1.0))
    raise ValueError(f"unknown schedule {config.type!r}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: SchedulerConfig, total_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_multiplier(step, total_steps, config))
