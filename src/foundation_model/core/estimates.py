"""Analytic parameter, memory and FLOP estimates computed from a :class:`ModelConfig`.

Everything here is torch-free and allocation-free, so the size of any configuration —
including ones far too large for the current machine — can be inspected *before* a model is
instantiated.  Parameter counts are exact (they mirror the module implementations and are
verified against instantiated models in the test-suite); memory and FLOP numbers are clearly
labelled approximations.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from foundation_model.core.config import GATED_FFN_TYPES, ModelConfig

DTYPE_BYTES: dict[str, int] = {
    "float64": 8,
    "float32": 4,
    "fp32": 4,
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "fp16": 2,
    "int8": 1,
}


def dtype_bytes(name: str) -> int:
    """Bytes per element for a dtype name (``float32``, ``bf16``, ...)."""
    try:
        return DTYPE_BYTES[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown dtype {name!r}; known: {sorted(DTYPE_BYTES)}") from None


# --------------------------------------------------------------------------------------
# Parameter counts
# --------------------------------------------------------------------------------------


def norm_params(config: ModelConfig, dim: int) -> int:
    """Parameters of one normalization layer over ``dim`` features."""
    if config.norm.type == "rmsnorm":
        return dim
    return dim * (2 if config.norm.bias else 1)


def attention_params(config: ModelConfig) -> int:
    """Parameters of one self-attention block (fused QKV + output projection [+ QK-norm])."""
    d, h, kv, hd = config.hidden_size, config.num_heads, config.num_kv_heads, config.head_dim
    qkv_out = (h + 2 * kv) * hd
    total = d * qkv_out + h * hd * d
    if config.attention.bias:
        total += qkv_out + d
    if config.attention.qk_norm:
        total += 2 * hd  # QK-norm is always RMSNorm over head_dim (separate q and k weights)
    return total


def ffn_params(hidden: int, intermediate: int, ffn_type: str, bias: bool) -> int:
    """Parameters of one dense feed-forward network."""
    if intermediate <= 0:
        return 0
    if ffn_type in GATED_FFN_TYPES:
        total = hidden * 2 * intermediate + intermediate * hidden
        if bias:
            total += 2 * intermediate + hidden
    else:
        total = 2 * hidden * intermediate
        if bias:
            total += intermediate + hidden
    return total


@dataclass(frozen=True)
class MoEParams:
    router: int
    experts_total: int
    shared: int
    per_expert: int

    @property
    def total(self) -> int:
        return self.router + self.experts_total + self.shared


def moe_layer_params(config: ModelConfig) -> MoEParams:
    """Parameters of one mixture-of-experts FFN layer."""
    moe, d = config.moe, config.hidden_size
    per_expert = ffn_params(d, config.expert_intermediate_size, config.ffn.type, config.ffn.bias)
    router = d * moe.num_experts + (moe.num_experts if moe.router_bias else 0)
    shared = 0
    if moe.num_shared_experts > 0:
        shared = ffn_params(d, config.expert_intermediate_size * moe.num_shared_experts, config.ffn.type, config.ffn.bias)
    return MoEParams(router=router, experts_total=moe.num_experts * per_expert, shared=shared, per_expert=per_expert)


@dataclass(frozen=True)
class ParameterBreakdown:
    """Exact parameter count of a configuration, split by component."""

    embedding: int
    attention: int
    dense_feedforward: int
    moe_experts: int
    moe_router: int
    norms: int
    lm_head: int
    total: int
    active_per_token: int

    @property
    def non_embedding(self) -> int:
        """Parameters excluding the token embedding and an untied output head."""
        return self.total - self.embedding - self.lm_head

    def as_dict(self) -> dict[str, int]:
        data = asdict(self)
        data["non_embedding"] = self.non_embedding
        return data


def count_parameters(config: ModelConfig) -> ParameterBreakdown:
    """Exact analytic parameter count (shared/tied tensors counted once)."""
    d, v, layers = config.hidden_size, config.vocab_size, config.num_layers
    embedding = v * d
    lm_head = 0 if config.output.tie_word_embeddings else v * d
    attn = layers * attention_params(config)
    norms_per_layer = 2 * norm_params(config, d) * (2 if config.norm.placement == "sandwich" else 1)
    norms = layers * norms_per_layer + norm_params(config, d)

    dense_ffn = ffn_params(d, config.intermediate_size, config.ffn.type, config.ffn.bias)
    dense_total = moe_experts = moe_router = 0
    active_ffn = 0
    moe = moe_layer_params(config) if config.uses_moe else None
    for is_moe in config.moe_layer_flags():
        if is_moe and moe is not None:
            moe_experts += moe.experts_total + moe.shared
            moe_router += moe.router
            active_ffn += moe.router + config.moe.top_k * moe.per_expert + moe.shared
        else:
            dense_total += dense_ffn
            active_ffn += dense_ffn
    total = embedding + lm_head + attn + norms + dense_total + moe_experts + moe_router
    active = embedding + lm_head + attn + norms + active_ffn
    return ParameterBreakdown(
        embedding=embedding,
        attention=attn,
        dense_feedforward=dense_total,
        moe_experts=moe_experts,
        moe_router=moe_router,
        norms=norms,
        lm_head=lm_head,
        total=total,
        active_per_token=active,
    )


# --------------------------------------------------------------------------------------
# Memory estimates
# --------------------------------------------------------------------------------------


def weights_bytes(config: ModelConfig, dtype: str = "float32") -> int:
    """Bytes needed to hold the parameters in ``dtype``."""
    return count_parameters(config).total * dtype_bytes(dtype)


def kv_cache_bytes(config: ModelConfig, batch_size: int, seq_len: int, dtype: str = "float32") -> int:
    """Bytes of a full (non-evicting) KV cache for ``batch_size`` sequences of ``seq_len``."""
    per_token = 2 * config.num_layers * config.num_kv_heads * config.head_dim
    return per_token * batch_size * seq_len * dtype_bytes(dtype)


@dataclass(frozen=True)
class TrainingMemoryEstimate:
    """Rough per-device training memory (no sharding).  All values in bytes."""

    parameters: int
    gradients: int
    optimizer_states: int
    activations: int
    logits: int

    @property
    def total(self) -> int:
        return self.parameters + self.gradients + self.optimizer_states + self.activations + self.logits

    def as_dict(self) -> dict[str, int]:
        data = asdict(self)
        data["total"] = self.total
        return data


def training_memory_estimate(
    config: ModelConfig,
    micro_batch_size: int,
    seq_len: int,
    *,
    activation_checkpointing: bool = False,
    compute_dtype: str = "bfloat16",
) -> TrainingMemoryEstimate:
    """Approximate memory for AdamW mixed-precision training on a single device.

    Assumes fp32 master weights (4 B), fp32 gradients (4 B) and two fp32 Adam moments (8 B)
    per parameter.  Activation memory follows Korthikanti et al. (2022): about
    ``s*b*h*(34 + 5*a*s/h)`` bytes per layer for 16-bit activations without recomputation, and
    roughly ``2*s*b*h`` per layer with full activation checkpointing.  Treat as an estimate.
    """
    n = count_parameters(config).total
    s, b, h, a = seq_len, micro_batch_size, config.hidden_size, config.num_heads
    act_scale = dtype_bytes(compute_dtype) / 2.0
    if activation_checkpointing:
        per_layer = 2.0 * s * b * h
    else:
        per_layer = s * b * h * (34.0 + 5.0 * a * s / h)
    activations = int(config.num_layers * per_layer * act_scale)
    logits = int(2 * b * s * config.vocab_size * 4)  # fp32 logits + their gradient
    return TrainingMemoryEstimate(
        parameters=4 * n,
        gradients=4 * n,
        optimizer_states=8 * n,
        activations=activations,
        logits=logits,
    )


# --------------------------------------------------------------------------------------
# FLOP estimates
# --------------------------------------------------------------------------------------


def _mean_attended_context(seq_len: int, window: int | None) -> float:
    """Average number of keys attended per query in a causal sequence of ``seq_len``."""
    if window is None or window >= seq_len:
        return (seq_len + 1) / 2.0
    # positions 0..w-1 attend i+1 keys, the rest attend w keys
    full = window * (window + 1) / 2.0 + (seq_len - window) * window
    return full / seq_len


def forward_flops_per_token(config: ModelConfig, seq_len: int) -> float:
    """Approximate forward FLOPs per token (2 FLOPs per multiply-accumulate).

    Includes all dense projections (active experts only for MoE), the output head, and the
    QK^T and AV products averaged over a causal sequence of length ``seq_len``.
    """
    breakdown = count_parameters(config)
    matmul_params = breakdown.active_per_token - breakdown.embedding
    if config.output.tie_word_embeddings:
        matmul_params += config.vocab_size * config.hidden_size  # tied head still performs a matmul
    flops = 2.0 * matmul_params
    width = config.num_heads * config.head_dim
    for kind in config.layer_attention_types():
        window = config.attention.sliding_window if kind == "local" else None
        flops += 4.0 * width * _mean_attended_context(seq_len, window)
    return flops


def training_flops_per_token(config: ModelConfig, seq_len: int) -> float:
    """Forward + backward ≈ 3 x forward."""
    return 3.0 * forward_flops_per_token(config, seq_len)


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------


def format_count(n: float) -> str:
    """Human-readable count: 1234 -> '1.23K', 8.03e9 -> '8.03B'."""
    for unit, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.2f}{unit}"
    return str(int(n))


def format_bytes(n: float) -> str:
    """Human-readable binary size: 1536 -> '1.50 KiB'."""
    if n < 1024:
        return f"{int(n)} B"
    exponent = min(int(math.log(n, 1024)), 5)
    return f"{n / 1024**exponent:.2f} {['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'][exponent]}"
