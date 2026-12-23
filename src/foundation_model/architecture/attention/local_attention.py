"""Sliding-window (local) attention utilities and local/global layer patterns.

Local layers restrict each query to the ``sliding_window`` most recent positions (itself
included).  Alternating local/global stacks (e.g. ``L G L G ...``) trade a little modelling
power for attention cost that grows linearly rather than quadratically on local layers.  The
mask itself is produced by :func:`~foundation_model.architecture.attention.causal_attention.build_attention_mask`.
"""

from __future__ import annotations

import torch

from foundation_model.core.config import ModelConfig


def sliding_window_mask(q_len: int, kv_len: int, window: int, device: torch.device | None = None) -> torch.Tensor:
    """Boolean ``(q_len, kv_len)`` causal sliding-window mask (bottom-right aligned)."""
    if window < 1:
        raise ValueError("window must be >= 1")
    past = kv_len - q_len
    q = torch.arange(past, kv_len, device=device).unsqueeze(-1)
    k = torch.arange(kv_len, device=device).unsqueeze(0)
    return (k <= q) & ((q - k) < window)


def describe_attention_pattern(config: ModelConfig) -> str:
    """Compact pattern string, e.g. ``'L G L G'`` (L = local, G = global)."""
    return " ".join("G" if kind == "global" else "L" for kind in config.layer_attention_types())


def receptive_field(config: ModelConfig) -> int | None:
    """Maximum token distance information can travel through the stack.

    ``None`` means unbounded (at least one global layer).  For an all-local stack every layer
    extends the reach by ``window - 1`` positions.
    """
    kinds = config.layer_attention_types()
    if "global" in kinds:
        return None
    window = config.attention.sliding_window or 1
    return len(kinds) * (window - 1)
