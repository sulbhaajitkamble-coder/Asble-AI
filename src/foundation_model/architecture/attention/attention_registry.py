"""Attention kernels ("backends") and their registry.

Every backend has the signature::

    fn(q, k, v, *, mask, is_causal, dropout_p, scale, softcap) -> out

with ``q: (B, Hq, Tq, D)``, ``k, v: (B, Hkv, Tk, D)`` and ``out: (B, Hq, Tq, D)``.
Grouped-query attention maps query head ``h`` to key/value head ``h // (Hq // Hkv)``.

* ``sdpa`` — :func:`torch.nn.functional.scaled_dot_product_attention`, which dispatches to
  FlashAttention / memory-efficient / math kernels depending on hardware and inputs.
* ``math`` — an explicit reference implementation (float32 softmax).  It is the only backend
  that supports attention logit soft-capping, and it serves as the correctness oracle in tests.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from foundation_model.architecture.attention.causal_attention import dense_causal_mask
from foundation_model.core.errors import ConfigError, ShapeError
from foundation_model.core.registry import Registry

AttentionFunction = Callable[..., torch.Tensor]
ATTENTION_BACKENDS: Registry[AttentionFunction] = Registry("attention backend")


def _torch_version() -> tuple[int, int]:
    parts = torch.__version__.split("+")[0].split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (ValueError, IndexError):  # pragma: no cover
        return (0, 0)


SDPA_AVAILABLE = hasattr(F, "scaled_dot_product_attention")
SDPA_SUPPORTS_GQA = SDPA_AVAILABLE and _torch_version() >= (2, 5)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand ``(B, Hkv, T, D)`` to ``(B, Hkv * n_rep, T, D)`` (same as ``repeat_interleave``)."""
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def _check_shapes(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> int:
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ShapeError("q, k, v must be 4-D (batch, heads, seq, head_dim)")
    if k.shape != v.shape:
        raise ShapeError(f"k and v shapes differ: {tuple(k.shape)} vs {tuple(v.shape)}")
    if q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ShapeError(f"incompatible q {tuple(q.shape)} and k {tuple(k.shape)}")
    if q.shape[1] % k.shape[1]:
        raise ShapeError(f"query heads ({q.shape[1]}) must be a multiple of kv heads ({k.shape[1]})")
    return q.shape[1] // k.shape[1]


@ATTENTION_BACKENDS.register("math")
def math_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
    scale: float | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    """Reference scaled dot-product attention; scores and softmax in at least float32."""
    n_rep = _check_shapes(q, k, v)
    k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    compute = torch.promote_types(q.dtype, torch.float32)
    scores = torch.matmul(q.to(compute), k.to(compute).transpose(-1, -2)) * scale
    if softcap is not None:
        scores = softcap * torch.tanh(scores / softcap)
    if is_causal:
        scores = scores.masked_fill(~dense_causal_mask(q.shape[-2], k.shape[-2], q.device), float("-inf"))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    if dropout_p > 0.0:
        probs = F.dropout(probs, p=dropout_p, training=True)
    return torch.matmul(probs.to(v.dtype), v)


@ATTENTION_BACKENDS.register("sdpa")
def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
    scale: float | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    """PyTorch fused SDPA; uses native GQA (``enable_gqa``) on torch >= 2.5."""
    if softcap is not None:
        raise ConfigError("the 'sdpa' backend does not support attention softcap; use backend 'math'")
    if not SDPA_AVAILABLE:  # pragma: no cover - torch < 2.0
        raise ConfigError("torch.nn.functional.scaled_dot_product_attention is unavailable")
    n_rep = _check_shapes(q, k, v)
    kwargs: dict[str, Any] = {}
    if n_rep > 1:
        if SDPA_SUPPORTS_GQA:
            kwargs["enable_gqa"] = True
        else:  # pragma: no cover - older torch
            k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs
    )


def resolve_backend_name(name: str, *, softcap: float | None) -> str:
    """Map ``auto`` to a concrete backend and reject unsupported combinations."""
    if name == "auto":
        return "sdpa" if SDPA_AVAILABLE and softcap is None else "math"
    if name not in ATTENTION_BACKENDS:
        raise ConfigError(f"Unknown attention backend {name!r}; available: {ATTENTION_BACKENDS.names()}")
    if name == "sdpa" and softcap is not None:
        raise ConfigError("attention.softcap requires the 'math' backend (SDPA has no soft-capping)")
    return name


def get_backend(name: str) -> AttentionFunction:
    return ATTENTION_BACKENDS.get(name)
