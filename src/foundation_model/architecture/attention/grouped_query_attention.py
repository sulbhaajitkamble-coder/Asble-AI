"""Grouped-query causal self-attention (covers MHA and MQA as special cases).

Data flow (shapes for batch ``B``, new tokens ``T``, hidden ``d``)::

    x (B, T, d)
      -> fused QKV projection -> q (B, Hq, T, D), k/v (B, Hkv, T, D)
      -> optional QK-norm (per-head RMSNorm)
      -> rotary embedding on q and k
      -> append k/v to the KV cache (if any): k/v (B, Hkv, T_past + T, D)
      -> attention kernel (SDPA or reference math) with the shared causal mask
      -> merge heads (B, T, Hq * D) -> output projection (B, T, d)

Query head ``h`` reads key/value head ``h // (Hq // Hkv)``.
"""

from __future__ import annotations

import torch
from torch import nn

from foundation_model.architecture.attention.attention_registry import get_backend, resolve_backend_name
from foundation_model.architecture.attention.causal_attention import AttentionMask
from foundation_model.architecture.attention.kv_cache import KVCache
from foundation_model.architecture.attention.qk_norm import QKNorm
from foundation_model.architecture.cpu_math import Linear
from foundation_model.architecture.positional.rope import apply_rotary_embedding
from foundation_model.core.config import ModelConfig
from foundation_model.core.errors import ConfigError, ShapeError
from foundation_model.core.initialization import mark_residual_projection


class GroupedQueryAttention(nn.Module):
    """Causal self-attention with ``num_kv_heads`` key/value heads shared by query groups."""

    def __init__(self, config: ModelConfig, layer_idx: int, attention_type: str = "global") -> None:
        super().__init__()
        if attention_type not in ("global", "local"):
            raise ConfigError(f"attention_type must be 'global' or 'local', got {attention_type!r}")
        att = config.attention
        self.layer_idx = layer_idx
        self.attention_type = attention_type
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        if self.num_heads % self.num_kv_heads:
            raise ConfigError("num_heads must be divisible by num_kv_heads")
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_proj = Linear(self.hidden_size, self.q_size + 2 * self.kv_size, bias=att.bias)
        self.o_proj = mark_residual_projection(Linear(self.q_size, self.hidden_size, bias=att.bias))
        self.qk_norm = QKNorm(self.head_dim, eps=config.norm.eps) if att.qk_norm else None

        self.scale = att.scale if att.scale is not None else self.head_dim**-0.5
        self.softcap = att.softcap
        self.dropout_p = att.dropout
        self.backend = resolve_backend_name(att.backend, softcap=att.softcap)
        self._attend = get_backend(self.backend)
        self.sliding_window = att.sliding_window if attention_type == "local" else None
        self.interleaved_rope = config.rope.interleaved

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: AttentionMask,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        if hidden_states.dim() != 3 or hidden_states.shape[-1] != self.hidden_size:
            raise ShapeError(
                f"attention expected (batch, seq, {self.hidden_size}), got {tuple(hidden_states.shape)}"
            )
        batch, seq, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = q.view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)
        q = apply_rotary_embedding(q, cos, sin, interleaved=self.interleaved_rope)
        k = apply_rotary_embedding(k, cos, sin, interleaved=self.interleaved_rope)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)
        if k.shape[2] != attention_mask.kv_len or seq != attention_mask.q_len:
            raise ShapeError(
                f"layer {self.layer_idx}: mask expects q_len={attention_mask.q_len}, kv_len={attention_mask.kv_len} "
                f"but got q_len={seq}, kv_len={k.shape[2]} (inconsistent KV cache?)"
            )

        out = self._attend(
            q,
            k,
            v,
            mask=attention_mask.mask,
            is_causal=attention_mask.is_causal,
            dropout_p=self.dropout_p if self.training else 0.0,
            scale=self.scale,
            softcap=self.softcap,
        )
        out = out.transpose(1, 2).reshape(batch, seq, self.q_size)
        return self.o_proj(out)

    def extra_repr(self) -> str:
        return (
            f"heads={self.num_heads}, kv_heads={self.num_kv_heads}, head_dim={self.head_dim}, "
            f"type={self.attention_type}, window={self.sliding_window}, backend={self.backend}, "
            f"qk_norm={self.qk_norm is not None}, softcap={self.softcap}"
        )
