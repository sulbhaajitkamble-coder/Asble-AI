"""Attention system: kernels, masks, MHA/GQA/MQA modules, QK-norm, KV caches, local attention."""

from __future__ import annotations

from foundation_model.architecture.attention.attention_registry import (
    ATTENTION_BACKENDS,
    math_attention,
    repeat_kv,
    resolve_backend_name,
    sdpa_attention,
)
from foundation_model.architecture.attention.causal_attention import AttentionMask, build_attention_mask
from foundation_model.architecture.attention.grouped_query_attention import GroupedQueryAttention
from foundation_model.architecture.attention.kv_cache import DynamicKVCache, KVCache, StaticKVCache
from foundation_model.architecture.attention.multihead_attention import MultiHeadAttention, MultiQueryAttention
from foundation_model.architecture.attention.qk_norm import QKNorm
from foundation_model.core.config import ModelConfig


def build_attention(config: ModelConfig, layer_idx: int, attention_type: str = "global") -> GroupedQueryAttention:
    """Pick the attention class matching the configured head layout."""
    variant = config.attention_variant
    if variant == "mha":
        return MultiHeadAttention(config, layer_idx, attention_type)
    if variant == "mqa":
        return MultiQueryAttention(config, layer_idx, attention_type)
    return GroupedQueryAttention(config, layer_idx, attention_type)


__all__ = [
    "ATTENTION_BACKENDS",
    "AttentionMask",
    "DynamicKVCache",
    "GroupedQueryAttention",
    "KVCache",
    "MultiHeadAttention",
    "MultiQueryAttention",
    "QKNorm",
    "StaticKVCache",
    "build_attention",
    "build_attention_mask",
    "math_attention",
    "repeat_kv",
    "resolve_backend_name",
    "sdpa_attention",
]
