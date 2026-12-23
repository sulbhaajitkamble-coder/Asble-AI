"""Model assembly: backbone, output head and the complete causal language model."""

from __future__ import annotations

from foundation_model.architecture.model.language_model import (
    LARGE_MODEL_PARAMETER_THRESHOLD,
    CausalLMOutput,
    FoundationLM,
    check_allocation,
)
from foundation_model.architecture.model.output_head import LMHead, inspect_logits, soft_cap
from foundation_model.architecture.model.transformer import (
    BackboneOutput,
    TransformerBackbone,
    positions_from_attention_mask,
)

__all__ = [
    "LARGE_MODEL_PARAMETER_THRESHOLD",
    "BackboneOutput",
    "CausalLMOutput",
    "FoundationLM",
    "LMHead",
    "TransformerBackbone",
    "check_allocation",
    "inspect_logits",
    "positions_from_attention_mask",
    "soft_cap",
]
