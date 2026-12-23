"""LoRA settings (plain data: importing this module does not import PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass, field

#: The linear layers of this project's Transformer blocks: the fused query/key/value and
#: output projections of attention, and the fused gate/up and down projections of the MLP.
DEFAULT_TARGET_MODULES = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


@dataclass
class LoRAConfig:
    """Low-rank adapters on a frozen base model (Hu et al., 2021).

    Each adapted layer adds ``(alpha / rank) * B @ A`` to its weight, with ``A`` of shape
    ``(rank, in_features)`` and ``B`` of shape ``(out_features, rank)``.  ``B`` starts at
    zero, so an untrained adapter leaves the model's outputs unchanged.
    """

    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    # Recompute each Transformer block's activations during the backward pass instead of
    # storing them: much less memory for somewhat more compute (no effect on the result).
    activation_checkpointing: bool = True

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank

    def problems(self) -> list[str]:
        issues = []
        if not 1 <= self.rank <= 1024:
            issues.append("lora.rank must be in 1..1024")
        if not self.alpha > 0:
            issues.append("lora.alpha must be > 0")
        if not 0.0 <= self.dropout < 1.0:
            issues.append("lora.dropout must be in [0, 1)")
        if not self.target_modules or any(not t.strip() or "." in t for t in self.target_modules):
            issues.append("lora.target_modules must list layer names such as 'qkv_proj' (no dots)")
        if len(set(self.target_modules)) != len(self.target_modules):
            issues.append("lora.target_modules has duplicates")
        return issues
