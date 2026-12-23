"""Inverse-frequency computation for RoPE, including long-context scaling methods.

All frequency maths is done in float64 on the CPU (even inside a meta-device context) and
returned as float32.  Each method returns
``(inv_freq, attention_scaling)`` where ``attention_scaling`` multiplies cos/sin (and hence
scales attention logits by its square), as YaRN prescribes.

References
----------
* Su et al. (2021) RoFormer — rotary position embedding.
* Chen et al. (2023) — position interpolation (``linear``).
* bloc97 (2023) — NTK-aware scaled RoPE (``ntk``).
* Peng et al. (2023) YaRN (``yarn``).
* Meta (2024) Llama 3.1 frequency smoothing (``llama3``).
"""

from __future__ import annotations

import math

import torch

from foundation_model.core.config import RoPEScalingConfig
from foundation_model.core.errors import ConfigError


def base_inv_freq(rotary_dim: int, theta: float) -> torch.Tensor:
    """Standard RoPE inverse frequencies ``theta ** (-2i / d)`` (float64)."""
    if rotary_dim < 2 or rotary_dim % 2:
        raise ConfigError(f"rotary dimension must be an even number >= 2, got {rotary_dim}")
    exponents = torch.arange(0, rotary_dim, 2, dtype=torch.float64, device="cpu") / rotary_dim
    return 1.0 / (theta**exponents)


def _yarn_correction_dim(num_rotations: float, dim: int, theta: float, original_len: int) -> float:
    """Dimension index whose wavelength completes ``num_rotations`` within ``original_len``."""
    return (dim * math.log(original_len / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(theta))


def _yarn(inv_freq: torch.Tensor, dim: int, theta: float, cfg: RoPEScalingConfig) -> tuple[torch.Tensor, float]:
    assert cfg.original_max_seq_len is not None  # guaranteed by config validation
    low = max(math.floor(_yarn_correction_dim(cfg.beta_fast, dim, theta, cfg.original_max_seq_len)), 0)
    high = min(math.ceil(_yarn_correction_dim(cfg.beta_slow, dim, theta, cfg.original_max_seq_len)), dim - 1)
    high_f = float(high) + (0.001 if low == high else 0.0)
    ramp = ((torch.arange(dim // 2, dtype=torch.float64, device="cpu") - low) / (high_f - low)).clamp(0.0, 1.0)
    extrapolation_weight = 1.0 - ramp  # 1 -> keep original (high-frequency) dims
    interpolated = inv_freq / cfg.factor
    blended = interpolated * (1.0 - extrapolation_weight) + inv_freq * extrapolation_weight
    attention = cfg.attention_factor if cfg.attention_factor is not None else 0.1 * math.log(cfg.factor) + 1.0
    return blended, float(attention)


def _llama3(inv_freq: torch.Tensor, cfg: RoPEScalingConfig) -> torch.Tensor:
    assert cfg.original_max_seq_len is not None
    original = float(cfg.original_max_seq_len)
    low_freq_wavelen = original / cfg.low_freq_factor
    high_freq_wavelen = original / cfg.high_freq_factor
    wavelen = 2.0 * math.pi / inv_freq
    scaled = torch.where(wavelen > low_freq_wavelen, inv_freq / cfg.factor, inv_freq)
    smooth = (original / wavelen - cfg.low_freq_factor) / (cfg.high_freq_factor - cfg.low_freq_factor)
    smoothed = (1.0 - smooth) * inv_freq / cfg.factor + smooth * inv_freq
    is_medium = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
    return torch.where(is_medium, smoothed, scaled)


def compute_inv_freq(rotary_dim: int, theta: float, scaling: RoPEScalingConfig) -> tuple[torch.Tensor, float]:
    """Return ``(inv_freq[float32, rotary_dim // 2], attention_scaling)``."""
    scaling.validate()
    inv = base_inv_freq(rotary_dim, theta)
    kind = scaling.type
    if kind == "none":
        return inv.float(), 1.0
    if kind == "linear":
        return (inv / scaling.factor).float(), 1.0
    if kind == "ntk":
        exponent = rotary_dim / (rotary_dim - 2) if rotary_dim > 2 else 1.0
        return base_inv_freq(rotary_dim, theta * scaling.factor**exponent).float(), 1.0
    if kind == "yarn":
        freqs, attention = _yarn(inv, rotary_dim, theta, scaling)
        return freqs.float(), attention
    if kind == "llama3":
        return _llama3(inv, scaling).float(), 1.0
    raise ConfigError(f"Unknown RoPE scaling type {kind!r}")
