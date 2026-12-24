"""The complete causal language model: backbone + LM head.

``FoundationLM`` is an original decoder-only Transformer implementation.  A freshly
constructed instance has **random weights** and carries ``weights_status = RANDOM_INIT``;
it cannot produce meaningful language until it has been trained, which this project never
does without the explicit, owner-approved procedure described in ``docs/TRAINING_GUIDE.md``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch
from torch import nn

from foundation_model.architecture.attention.kv_cache import DynamicKVCache, KVCache
from foundation_model.architecture.experts.moe import MoEAuxOutput
from foundation_model.architecture.model.output_head import LMHead
from foundation_model.architecture.model.transformer import TransformerBackbone
from foundation_model.core.config import ModelConfig
from foundation_model.core.device import available_device_memory
from foundation_model.core.errors import LargeModelRefusedError, ResourceLimitError
from foundation_model.core.estimates import count_parameters, format_bytes, format_count
from foundation_model.core.initialization import initialize_weights, seeded_rng
from foundation_model.core.metadata import WeightsStatus

#: Models above this many parameters are only built on the meta device unless the caller
#: passes ``allow_large_allocation=True``.  Prevents accidental multi-GB allocations.
LARGE_MODEL_PARAMETER_THRESHOLD = 2_000_000_000


@dataclass
class CausalLMOutput:
    """Model outputs.

    ``logits``: float32 ``(B, T_kept, V)`` unnormalized scores (no softmax applied).
    ``aux_loss``: sum of weighted MoE auxiliary losses (``None`` for dense models).
    """

    logits: torch.Tensor
    kv_cache: KVCache | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    aux_loss: torch.Tensor | None = None
    moe_aux: list[MoEAuxOutput] = field(default_factory=list)


def check_allocation(
    config: ModelConfig,
    device: torch.device,
    allow_large_allocation: bool = False,
    *,
    dtype: torch.dtype | None = None,
    weight_bytes: int | None = None,
) -> None:
    """Refuse to allocate models that are unreasonably large for ``device``.

    Raises :class:`ResourceLimitError` when the parameter count exceeds
    :data:`LARGE_MODEL_PARAMETER_THRESHOLD` (without explicit permission) or when the
    weights (in ``dtype``, default: the default float type; or ``weight_bytes`` when the
    caller knows the real size, e.g. of a quantized checkpoint) would not fit in the
    device's currently free memory.
    """
    if device.type == "meta":
        return
    params = count_parameters(config).total
    needed = weight_bytes if weight_bytes is not None else \
        params * torch.empty((), dtype=dtype or torch.get_default_dtype()).element_size()
    if params > LARGE_MODEL_PARAMETER_THRESHOLD and not allow_large_allocation:
        raise LargeModelRefusedError(
            f"Refusing to allocate '{config.name}' with {format_count(params)} parameters "
            f"({format_bytes(needed)} of weights) on {device}. Build it on the meta device for "
            "inspection (`with torch.device('meta'): ...`) or pass allow_large_allocation=True "
            "when you genuinely intend to allocate it."
        )
    free = available_device_memory(device)
    if free is not None and needed > 0.9 * free:
        raise ResourceLimitError(
            f"'{config.name}' needs about {format_bytes(needed)} for weights but only {format_bytes(free)} "
            f"is available on {device}."
        )


class FoundationLM(nn.Module):
    """Decoder-only Transformer language model.

    Args:
        config: validated :class:`ModelConfig`.
        init_weights: initialise parameters after construction (``True``).  Set ``False`` when
            the weights will immediately be overwritten by a checkpoint.
        seed: optional seed for reproducible construction and initialization.  With a seed,
            the caller's global RNG state is left exactly as it was.
        allow_large_allocation: permit allocating models above the safety threshold.
    """

    def __init__(
        self,
        config: ModelConfig,
        *,
        init_weights: bool = True,
        seed: int | None = None,
        allow_large_allocation: bool = False,
    ) -> None:
        config.validate()
        device = torch.empty(0).device
        check_allocation(config, device, allow_large_allocation)
        super().__init__()
        self.config = config
        # Module constructors draw default values from the global RNG; with a seed the whole
        # construction runs inside a forked, seeded RNG so the caller's state is untouched.
        rng = seeded_rng(seed, device) if seed is not None else contextlib.nullcontext()
        with rng:
            self.model = TransformerBackbone(config)
            self.lm_head = LMHead(
                config.hidden_size,
                config.vocab_size,
                tied=config.output.tie_word_embeddings,
                logit_scale=config.output.logit_scale,
                softcap=config.output.final_logit_softcap,
            )
        #: Provenance of the current weights; loaders update it from checkpoint metadata.
        self.weights_status: WeightsStatus = WeightsStatus.RANDOM_INIT
        if init_weights:
            self.init_weights(seed)

    # ------------------------------------------------------------------ weights
    def init_weights(self, seed: int | None = None) -> None:
        """(Re-)initialise all parameters and buffers; marks the weights as random."""
        initialize_weights(self, self.config, seed=seed)
        self.weights_status = WeightsStatus.RANDOM_INIT

    @property
    def is_trained(self) -> bool:
        return self.weights_status.is_trained

    @property
    def weights_warning(self) -> str | None:
        return self.weights_status.warning

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens.embedding

    def output_weight(self) -> torch.Tensor:
        """The matrix projecting hidden states to logits (the embedding matrix when tied)."""
        if self.lm_head.proj is None:
            return self.model.embed_tokens.weight
        return self.lm_head.proj.weight

    def num_parameters(self, *, exclude_embeddings: bool = False, trainable_only: bool = False) -> int:
        """Count unique parameters (tied tensors counted once)."""
        seen: set[int] = set()
        total = 0
        embedding_id = id(self.model.embed_tokens.weight)
        for param in self.parameters():
            if id(param) in seen or (trainable_only and not param.requires_grad):
                continue
            seen.add(id(param))
            if exclude_embeddings and id(param) == embedding_id:
                continue
            total += param.numel()
        return total

    def describe(self) -> dict[str, object]:
        """Human-readable summary used by CLIs, the API and reports."""
        cfg = self.config
        first = next(self.parameters())
        return {
            "name": cfg.name,
            "parameters": self.num_parameters(),
            "parameters_human": format_count(self.num_parameters()),
            "weights_status": self.weights_status.value,
            "weights_trained": self.is_trained,
            "warning": self.weights_warning,
            "dtype": str(first.dtype).replace("torch.", ""),
            "device": str(first.device),
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_layers": cfg.num_layers,
            "attention": f"{cfg.attention_variant} ({cfg.num_heads} q heads, {cfg.num_kv_heads} kv heads)",
            "layer_attention_types": cfg.layer_attention_types(),
            "max_seq_len": cfg.max_seq_len,
            "uses_moe": cfg.uses_moe,
            "config_sha256": cfg.sha256(),
        }

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
        inputs_embeds: torch.Tensor | None = None,
        logits_to_keep: int = 0,
        output_hidden_states: bool = False,
    ) -> CausalLMOutput:
        """Compute next-token logits.

        ``logits_to_keep=N > 0`` projects only the last ``N`` positions (decoding needs just
        the final one), saving the ``(B, T, V)`` projection for long prompts.
        """
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep must be >= 0")
        if use_cache and kv_cache is None:
            kv_cache = DynamicKVCache(self.config.num_layers)
        out = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            kv_cache=kv_cache,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
        )
        hidden = out.last_hidden_state
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        tied = self.model.embed_tokens.weight if self.lm_head.tied else None
        logits = self.lm_head(hidden, tied)
        aux_loss = None
        if out.moe_aux:
            aux_loss = torch.stack([aux.loss for aux in out.moe_aux]).sum()
        return CausalLMOutput(
            logits=logits,
            kv_cache=out.kv_cache,
            hidden_states=out.hidden_states,
            aux_loss=aux_loss,
            moe_aux=out.moe_aux,
        )

    def extra_repr(self) -> str:
        return f"name={self.config.name}, weights_status={self.weights_status.value}"
