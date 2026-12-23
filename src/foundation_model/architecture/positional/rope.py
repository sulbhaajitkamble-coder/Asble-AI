"""Rotary position embeddings (RoPE).

Shapes
------
``position_ids``: ``(B, T)`` integer positions (may differ per sequence, e.g. left padding).
``cos``/``sin``: ``(B, T, R)`` float32 where ``R`` is the rotary dimension.
Queries/keys: ``(B, H, T, D)`` with ``R <= D``; dimensions ``R:`` pass through unrotated
(partial rotary embeddings).

Two pairing conventions are supported: ``rotate_half`` (pairs ``(i, i + R/2)``, the
GPT-NeoX convention) and ``interleaved`` (pairs ``(2i, 2i+1)``, the original RoFormer/GPT-J
convention).  They are equivalent up to a fixed permutation of the head dimensions.
"""

from __future__ import annotations

import torch
from torch import nn

from foundation_model.architecture.positional.rope_scaling import compute_inv_freq
from foundation_model.core.config import RoPEScalingConfig
from foundation_model.core.errors import ShapeError


class RotaryEmbedding(nn.Module):
    """Computes cos/sin tables on the fly from integer positions (no length-limited cache).

    The inverse frequencies are deliberately *not* a registered buffer: they always stay
    float32 (``model.to(torch.bfloat16)`` would otherwise round them and corrupt positions
    at long range), are absent from checkpoints (they are a pure function of the config),
    and never need materialization after meta-device construction.  A float32 master copy
    lives on the CPU and is cached per device on first use.
    """

    def __init__(
        self,
        rotary_dim: int,
        theta: float = 10_000.0,
        scaling: RoPEScalingConfig | None = None,
        interleaved: bool = False,
    ) -> None:
        super().__init__()
        self.rotary_dim = rotary_dim
        self.theta = theta
        self.scaling = scaling or RoPEScalingConfig()
        self.interleaved = interleaved
        self._inv_freq_master = torch.empty(0)
        self._inv_freq_by_device: dict[torch.device, torch.Tensor] = {}
        self.attention_scaling = 1.0
        self.reset_buffers()

    @torch.no_grad()
    def reset_buffers(self) -> None:
        """Recompute the frequency table (also clears the per-device cache)."""
        inv_freq, self.attention_scaling = compute_inv_freq(self.rotary_dim, self.theta, self.scaling)
        self._inv_freq_master = inv_freq.to(device="cpu", dtype=torch.float32)
        self._inv_freq_by_device = {}

    @property
    def inv_freq(self) -> torch.Tensor:
        """Float32 inverse frequencies (CPU master copy), shape ``(rotary_dim // 2,)``."""
        return self._inv_freq_master

    def inv_freq_for(self, device: torch.device) -> torch.Tensor:
        cached = self._inv_freq_by_device.get(device)
        if cached is None:
            cached = self._inv_freq_master.to(device)
            self._inv_freq_by_device[device] = cached
        return cached

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.dim() != 2:
            raise ShapeError(f"position_ids must have shape (batch, seq), got {tuple(position_ids.shape)}")
        if position_ids.dtype.is_floating_point:
            raise ShapeError("position_ids must be an integer tensor")
        # Element-wise float32 maths: autocast never down-casts these ops.
        inv_freq = self.inv_freq_for(position_ids.device)
        freqs = position_ids.to(torch.float32)[..., None] * inv_freq[None, None, :]
        if self.interleaved:
            emb = torch.repeat_interleave(freqs, 2, dim=-1)
        else:
            emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        if self.attention_scaling != 1.0:
            cos = cos * self.attention_scaling
            sin = sin * self.attention_scaling
        return cos, sin

    def extra_repr(self) -> str:
        return (
            f"rotary_dim={self.rotary_dim}, theta={self.theta}, scaling={self.scaling.type}, "
            f"interleaved={self.interleaved}"
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """``(x1, x2) -> (-x2, x1)`` over the two halves of the last dimension."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rotate_interleaved(x: torch.Tensor) -> torch.Tensor:
    """``(x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)``."""
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((-odd, even), dim=-1).flatten(-2)


def apply_rotary_embedding(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, interleaved: bool = False
) -> torch.Tensor:
    """Rotate the first ``R`` features of ``x`` (``(B, H, T, D)``) by position-dependent angles.

    The rotation is computed in at least float32 and cast back to ``x.dtype``.
    """
    if x.dim() != 4:
        raise ShapeError(f"expected (batch, heads, seq, head_dim), got {tuple(x.shape)}")
    rot_dim = cos.shape[-1]
    if cos.shape != sin.shape or cos.dim() != 3:
        raise ShapeError("cos and sin must both have shape (batch, seq, rotary_dim)")
    if rot_dim > x.shape[-1] or rot_dim % 2:
        raise ShapeError(f"rotary dim {rot_dim} incompatible with head_dim {x.shape[-1]}")
    if cos.shape[0] not in (1, x.shape[0]) or cos.shape[1] != x.shape[2]:
        raise ShapeError(f"cos/sin shape {tuple(cos.shape)} does not match input {tuple(x.shape)}")
    compute = torch.promote_types(x.dtype, torch.float32)
    cos4, sin4 = cos[:, None].to(compute), sin[:, None].to(compute)
    x_rot = x[..., :rot_dim].to(compute)
    rotated = rotate_interleaved(x_rot) if interleaved else rotate_half(x_rot)
    out = (x_rot * cos4 + rotated * sin4).to(x.dtype)
    if rot_dim < x.shape[-1]:
        out = torch.cat((out, x[..., rot_dim:]), dim=-1)
    return out
