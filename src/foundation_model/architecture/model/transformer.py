"""Decoder-only Transformer backbone (embeddings -> decoder blocks -> final norm).

Tensor shapes (batch ``B``, new tokens ``T``, cached tokens ``P``, hidden ``d``)::

    input_ids        (B, T)        int64
    attention_mask   (B, P + T)    1 = real token, 0 = padding (optional; left padding)
    position_ids     (B, T)        default: derived from attention_mask, else P .. P+T-1
    hidden states    (B, T, d)
    cos / sin        (B, T, R)     rotary tables, shared by all layers
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from foundation_model.architecture.attention.causal_attention import AttentionMask, build_attention_mask
from foundation_model.architecture.attention.kv_cache import KVCache
from foundation_model.architecture.embeddings import TokenEmbedding
from foundation_model.architecture.experts.moe import MoEAuxOutput
from foundation_model.architecture.layers.decoder_block import DecoderBlock
from foundation_model.architecture.normalization import build_norm
from foundation_model.architecture.positional.rope import RotaryEmbedding
from foundation_model.core.config import ModelConfig
from foundation_model.core.errors import ContextLengthError, ShapeError


@dataclass
class BackboneOutput:
    last_hidden_state: torch.Tensor
    kv_cache: KVCache | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    moe_aux: list[MoEAuxOutput] = field(default_factory=list)


def positions_from_attention_mask(attention_mask: torch.Tensor, query_length: int) -> torch.Tensor:
    """Positions of the last ``query_length`` slots given a ``(B, P + T)`` padding mask.

    A token's position is the number of real tokens before it, so left-padded sequences
    start at position 0 and every row is consistent with its unpadded equivalent.
    """
    positions = attention_mask.long().cumsum(dim=-1) - 1
    positions = positions.clamp_min(0)
    return positions[:, -query_length:]


class TransformerBackbone(nn.Module):
    """Token embedding, a stack of :class:`DecoderBlock`, and the final normalization."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = TokenEmbedding(
            config.vocab_size,
            config.hidden_size,
            multiplier=config.embedding_multiplier,
            padding_idx=config.padding_idx,
            validate_inputs=config.validate_inputs,
        )
        self.embedding_dropout = nn.Dropout(config.embedding_dropout) if config.embedding_dropout > 0 else nn.Identity()
        self.rotary = RotaryEmbedding(
            config.rotary_dim, config.rope.theta, scaling=config.rope.scaling, interleaved=config.rope.interleaved
        )
        self.layer_types = config.layer_attention_types()
        moe_flags = config.moe_layer_flags()
        self.layers = nn.ModuleList(
            DecoderBlock(config, i, attention_type=self.layer_types[i], use_moe=moe_flags[i])
            for i in range(config.num_layers)
        )
        self.final_norm = build_norm(config)
        self.gradient_checkpointing = config.gradient_checkpointing

    # ------------------------------------------------------------------ helpers
    def _build_masks(
        self, batch: int, q_len: int, kv_len: int, device: torch.device, padding: torch.Tensor | None
    ) -> dict[str, AttentionMask]:
        masks: dict[str, AttentionMask] = {}
        for kind in set(self.layer_types):
            window = self.config.attention.sliding_window if kind == "local" else None
            masks[kind] = build_attention_mask(
                batch, q_len, kv_len, device=device, key_padding_mask=padding, sliding_window=window
            )
        return masks

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> BackboneOutput:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("provide exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            assert input_ids is not None
            hidden = self.embed_tokens(input_ids)
        else:
            if inputs_embeds.dim() != 3 or inputs_embeds.shape[-1] != self.config.hidden_size:
                raise ShapeError(
                    f"inputs_embeds must have shape (batch, seq, {self.config.hidden_size}), "
                    f"got {tuple(inputs_embeds.shape)}"
                )
            hidden = inputs_embeds
        batch, seq = hidden.shape[:2]
        if seq == 0:
            raise ShapeError("cannot run the model on an empty sequence")
        device = hidden.device

        past = kv_cache.get_seq_length() if kv_cache is not None else 0
        kv_len = past + seq
        if kv_len > self.config.max_seq_len:
            raise ContextLengthError(
                f"sequence length {kv_len} (cached {past} + new {seq}) exceeds max_seq_len={self.config.max_seq_len}"
            )

        padding: torch.Tensor | None = None
        if attention_mask is not None:
            if tuple(attention_mask.shape) != (batch, kv_len):
                raise ShapeError(
                    f"attention_mask must cover cached + new tokens: expected {(batch, kv_len)}, "
                    f"got {tuple(attention_mask.shape)}"
                )
            padding = attention_mask.to(device=device, dtype=torch.bool)
            if bool(padding.all()):
                padding = None  # no padding: use the cheaper kernel-native causal path

        if position_ids is None:
            if padding is not None:
                position_ids = positions_from_attention_mask(padding, seq)
            else:
                position_ids = torch.arange(past, kv_len, device=device).unsqueeze(0).expand(batch, seq)
        elif tuple(position_ids.shape) not in ((batch, seq), (1, seq)):
            raise ShapeError(f"position_ids must have shape {(batch, seq)}, got {tuple(position_ids.shape)}")
        position_ids = position_ids.to(device)
        if position_ids.shape[0] != batch:
            position_ids = position_ids.expand(batch, seq)

        cos, sin = self.rotary(position_ids)
        masks = self._build_masks(batch, seq, kv_len, device, padding)
        hidden = self.embedding_dropout(hidden)

        all_hidden: list[torch.Tensor] = []
        moe_aux: list[MoEAuxOutput] = []
        use_checkpointing = self.gradient_checkpointing and self.training and kv_cache is None and torch.is_grad_enabled()
        for layer in self.layers:
            if output_hidden_states:
                all_hidden.append(hidden)
            mask = masks[str(layer.attention_type)]
            if use_checkpointing:
                hidden, aux = checkpoint(layer, hidden, cos, sin, mask, None, use_reentrant=False)
            else:
                hidden, aux = layer(hidden, cos, sin, mask, kv_cache)
            if aux is not None:
                moe_aux.append(aux)
        hidden = self.final_norm(hidden)
        if output_hidden_states:
            all_hidden.append(hidden)
        return BackboneOutput(
            last_hidden_state=hidden,
            kv_cache=kv_cache,
            hidden_states=tuple(all_hidden) if output_hidden_states else None,
            moe_aux=moe_aux,
        )
