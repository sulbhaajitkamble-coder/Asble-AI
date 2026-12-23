"""Top-k token-choice router for mixture-of-experts layers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from foundation_model.core.errors import ShapeError


@dataclass
class RouterOutput:
    """Routing decision for ``N`` tokens.

    Attributes:
        expert_indices: ``(N, k)`` selected experts, best first.
        expert_weights: ``(N, k)`` combination weights (differentiable; >= float32).
        router_logits: ``(N, E)`` raw router logits (>= float32).
        router_probs: ``(N, E)`` router scores, softmax or sigmoid (>= float32).
    """

    expert_indices: torch.Tensor
    expert_weights: torch.Tensor
    router_logits: torch.Tensor
    router_probs: torch.Tensor


class TopKRouter(nn.Module):
    """Linear router choosing ``top_k`` of ``num_experts`` experts per token.

    Router maths runs in at least float32.  ``selection_bias`` implements auxiliary-loss-free load
    balancing (DeepSeek-V3 style): it shifts *which* experts are selected but never enters
    the combination weights, so it carries no gradient and does not distort the output mix.
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        *,
        scoring: str = "softmax",
        normalize_top_k: bool = True,
        bias: bool = False,
        jitter: float = 0.0,
    ) -> None:
        super().__init__()
        self.selection_bias: torch.Tensor  # registered as a buffer below
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        if scoring not in ("softmax", "sigmoid"):
            raise ValueError(f"unknown router scoring {scoring!r}")
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.scoring = scoring
        self.normalize_top_k = normalize_top_k
        self.jitter = jitter
        self.gate = nn.Linear(hidden_size, num_experts, bias=bias)
        self.register_buffer("selection_bias", torch.zeros(num_experts), persistent=True)

    @torch.no_grad()
    def reset_buffers(self) -> None:
        self.selection_bias.zero_()

    def _apply(self, fn, recurse=True):  # type: ignore[no-untyped-def]
        """Keep ``selection_bias`` in float32 when the module is cast (e.g. ``.to(bfloat16)``).

        Its updates are tiny (``aux_free_update_rate``) and would be rounded away in bf16.
        """
        original = self._buffers.get("selection_bias")
        result = super()._apply(fn, recurse)
        converted = self._buffers.get("selection_bias")
        if original is not None and converted is not None and converted.dtype != torch.float32:
            if original.is_meta or converted.is_meta:
                self._buffers["selection_bias"] = torch.zeros(converted.shape, dtype=torch.float32, device=converted.device)
            else:
                self._buffers["selection_bias"] = original.to(device=converted.device, dtype=torch.float32)
        return result

    def forward(self, x: torch.Tensor) -> RouterOutput:
        if x.dim() != 2 or x.shape[-1] != self.hidden_size:
            raise ShapeError(f"router expects (tokens, {self.hidden_size}), got {tuple(x.shape)}")
        compute = torch.promote_types(x.dtype, torch.float32)
        inputs = x.to(compute)
        if self.training and self.jitter > 0:
            inputs = inputs * torch.empty_like(inputs).uniform_(1.0 - self.jitter, 1.0 + self.jitter)
        bias = self.gate.bias.to(compute) if self.gate.bias is not None else None
        logits = F.linear(inputs, self.gate.weight.to(compute), bias)
        probs = torch.softmax(logits, dim=-1) if self.scoring == "softmax" else torch.sigmoid(logits)
        selection_scores = probs + self.selection_bias.to(compute)
        indices = torch.topk(selection_scores, self.top_k, dim=-1).indices
        weights = probs.gather(-1, indices)
        if self.normalize_top_k:
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return RouterOutput(expert_indices=indices, expert_weights=weights, router_logits=logits, router_probs=probs)

    def extra_repr(self) -> str:
        return f"experts={self.num_experts}, top_k={self.top_k}, scoring={self.scoring}, jitter={self.jitter}"
