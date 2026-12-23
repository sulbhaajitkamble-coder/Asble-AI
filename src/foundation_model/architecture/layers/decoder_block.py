"""Pre-normalization decoder block.

::

    x ──► Norm ──► CausalSelfAttention ──► [Norm]* ──► (+) ──► Norm ──► FFN / MoE ──► [Norm]* ──► (+) ──► out
    │                                                    ▲  │                                          ▲
    └──────────────────────── residual ──────────────────┘  └───────────────── residual ───────────────┘

``[Norm]*`` are the optional post-sublayer norms of ``norm.placement = "sandwich"``.
"""

from __future__ import annotations

import torch
from torch import nn

from foundation_model.architecture.attention import build_attention
from foundation_model.architecture.attention.causal_attention import AttentionMask
from foundation_model.architecture.attention.kv_cache import KVCache
from foundation_model.architecture.experts.moe import MoEAuxOutput, MoEFeedForward
from foundation_model.architecture.feedforward import build_feedforward
from foundation_model.architecture.layers.residual import Residual
from foundation_model.architecture.normalization import build_norm
from foundation_model.core.config import ModelConfig


class DecoderBlock(nn.Module):
    """One Transformer decoder layer: attention sub-layer then feed-forward sub-layer."""

    def __init__(self, config: ModelConfig, layer_idx: int, attention_type: str = "global", use_moe: bool = False) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_type = attention_type
        self.use_moe = use_moe
        sandwich = config.norm.placement == "sandwich"

        self.attention_norm = build_norm(config)
        self.attention = build_attention(config, layer_idx, attention_type)
        self.post_attention_norm = build_norm(config) if sandwich else None
        self.attention_residual = Residual(config.residual_dropout)

        self.ffn_norm = build_norm(config)
        self.ffn: nn.Module = MoEFeedForward(config, layer_idx) if use_moe else build_feedforward(config)
        self.post_ffn_norm = build_norm(config) if sandwich else None
        self.ffn_residual = Residual(config.residual_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: AttentionMask,
        kv_cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, MoEAuxOutput | None]:
        update = self.attention(self.attention_norm(hidden_states), cos, sin, attention_mask, kv_cache)
        if self.post_attention_norm is not None:
            update = self.post_attention_norm(update)
        hidden_states = self.attention_residual(hidden_states, update)

        aux: MoEAuxOutput | None = None
        normed = self.ffn_norm(hidden_states)
        if self.use_moe:
            update, aux = self.ffn(normed)
        else:
            update = self.ffn(normed)
        if self.post_ffn_norm is not None:
            update = self.post_ffn_norm(update)
        hidden_states = self.ffn_residual(hidden_states, update)
        return hidden_states, aux

    def extra_repr(self) -> str:
        return f"layer_idx={self.layer_idx}, attention={self.attention_type}, moe={self.use_moe}"
