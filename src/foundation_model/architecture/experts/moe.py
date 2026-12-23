"""Sparse mixture-of-experts feed-forward layer (token-choice top-k routing).

Algorithm for ``N`` tokens, ``E`` experts, top-``k``:

1. The router selects ``k`` experts per token with combination weights.
2. Assignments are ordered *slot-major* (all first choices, then all second choices, ...),
   so when an expert exceeds its capacity the lowest-ranked choices are dropped first.
3. Capacity per expert is ``max(min_capacity, ceil(capacity_factor * N * k / E))``;
   ``capacity_factor=None`` means dropless routing.  Training uses ``capacity_factor``,
   evaluation/inference uses ``eval_capacity_factor`` (dropless by default, so a token's
   output never depends on other sequences in the batch at inference time).
4. Each expert processes its tokens; outputs are scaled by the routing weights and
   scattered back with ``index_add_`` (float32 accumulation).  Dropped assignments
   contribute nothing — the residual connection carries those tokens through unchanged.
5. Optional shared experts process every token (DeepSeekMoE style).

The expert loop is a straightforward reference implementation; grouped-GEMM / expert
parallel kernels are future optimizations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from foundation_model.architecture.experts.load_balancing import load_balancing_loss, router_z_loss, tokens_per_expert
from foundation_model.architecture.experts.router import TopKRouter
from foundation_model.architecture.feedforward import build_feedforward
from foundation_model.core.config import ModelConfig
from foundation_model.core.errors import ShapeError


@dataclass
class MoEAuxOutput:
    """Auxiliary outputs of one MoE layer for one forward pass."""

    layer_idx: int
    loss: torch.Tensor
    load_balancing_loss: torch.Tensor
    z_loss: torch.Tensor
    tokens_per_expert: torch.Tensor
    dropped_fraction: float
    capacity: int


class MoEFeedForward(nn.Module):
    """Drop-in replacement for a dense FFN that returns ``(output, MoEAuxOutput)``."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        moe = config.moe
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_experts = moe.num_experts
        self.top_k = moe.top_k
        self.capacity_factor = moe.capacity_factor
        self.eval_capacity_factor = moe.eval_capacity_factor
        self.min_capacity = moe.min_capacity
        self.balancing = moe.balancing
        self.aux_loss_coef = moe.aux_loss_coef
        self.z_loss_coef = moe.z_loss_coef
        self.router = TopKRouter(
            config.hidden_size,
            moe.num_experts,
            moe.top_k,
            scoring=moe.scoring,
            normalize_top_k=moe.normalize_top_k,
            bias=moe.router_bias,
            jitter=moe.router_jitter,
        )
        expert_size = config.expert_intermediate_size
        self.experts = nn.ModuleList(build_feedforward(config, expert_size) for _ in range(moe.num_experts))
        self.shared_experts = (
            build_feedforward(config, expert_size * moe.num_shared_experts) if moe.num_shared_experts > 0 else None
        )

    def capacity(self, num_tokens: int) -> int:
        factor = self.capacity_factor if self.training else self.eval_capacity_factor
        dropless = num_tokens * self.top_k
        if factor is None:
            return dropless
        return min(dropless, max(self.min_capacity, math.ceil(factor * num_tokens * self.top_k / self.num_experts)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, MoEAuxOutput]:
        if x.dim() != 3 or x.shape[-1] != self.hidden_size:
            raise ShapeError(f"MoE expects (batch, seq, {self.hidden_size}), got {tuple(x.shape)}")
        batch, seq, dim = x.shape
        flat = x.reshape(-1, dim)
        n_tokens = flat.shape[0]
        route = self.router(flat)
        capacity = self.capacity(n_tokens)

        expert_ids = route.expert_indices.t().reshape(-1)  # slot-major priority order
        gate_weights = route.expert_weights.t().reshape(-1)
        token_ids = torch.arange(n_tokens, device=x.device).repeat(self.top_k)
        load = tokens_per_expert(route.expert_indices, self.num_experts)
        order = torch.argsort(expert_ids, stable=True)

        acc_dtype = torch.promote_types(x.dtype, torch.float32)
        output = torch.zeros(n_tokens, dim, dtype=acc_dtype, device=x.device)
        kept = 0
        start = 0
        for expert_idx, count in enumerate(load.tolist()):
            if count == 0:
                continue
            assignment = order[start : start + count]
            start += count
            if count > capacity:
                assignment = assignment[:capacity]
            tokens = token_ids[assignment]
            expert_out = self.experts[expert_idx](flat.index_select(0, tokens))
            output.index_add_(0, tokens, expert_out.to(acc_dtype) * gate_weights[assignment].to(acc_dtype).unsqueeze(-1))
            kept += int(assignment.numel())
        if self.shared_experts is not None:
            output = output + self.shared_experts(flat).to(acc_dtype)

        lb_loss = load_balancing_loss(route.router_probs, route.expert_indices, self.num_experts)
        z_loss = router_z_loss(route.router_logits)
        weighted = self.z_loss_coef * z_loss
        if self.balancing == "aux_loss":
            weighted = weighted + self.aux_loss_coef * lb_loss
        total_assignments = n_tokens * self.top_k
        aux = MoEAuxOutput(
            layer_idx=self.layer_idx,
            loss=weighted,
            load_balancing_loss=lb_loss.detach(),
            z_loss=z_loss.detach(),
            tokens_per_expert=load.detach(),
            dropped_fraction=0.0 if total_assignments == 0 else 1.0 - kept / total_assignments,
            capacity=capacity,
        )
        return output.to(x.dtype).view(batch, seq, dim), aux

    def extra_repr(self) -> str:
        return (
            f"experts={self.num_experts}, top_k={self.top_k}, capacity_factor={self.capacity_factor}, "
            f"eval_capacity_factor={self.eval_capacity_factor}, balancing={self.balancing}"
        )
