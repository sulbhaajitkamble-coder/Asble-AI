"""Load-balancing objectives and utilization monitoring for mixture-of-experts routing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # pragma: no cover
    from foundation_model.architecture.experts.router import TopKRouter


def tokens_per_expert(expert_indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Number of routed assignments per expert (``(E,)`` int64), before capacity dropping."""
    return torch.bincount(expert_indices.reshape(-1), minlength=num_experts)


def load_balancing_loss(router_probs: torch.Tensor, expert_indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Switch-Transformer / GShard auxiliary loss ``E * sum_e f_e * P_e``.

    ``f_e`` is the fraction of the ``N * k`` assignments routed to expert ``e`` (not
    differentiable); ``P_e`` is the mean router probability of ``e`` (differentiable).  The
    loss equals 1.0 under perfectly uniform routing and grows as routing concentrates.
    Scores are re-normalized per token so the loss is also meaningful for sigmoid scoring.
    """
    n_tokens, top_k = expert_indices.shape
    if n_tokens == 0:
        return router_probs.sum() * 0.0
    probs = router_probs / router_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    counts = torch.zeros(num_experts, device=probs.device, dtype=probs.dtype)
    counts.scatter_add_(
        0, expert_indices.reshape(-1), torch.ones(expert_indices.numel(), device=probs.device, dtype=probs.dtype)
    )
    fraction = counts / float(n_tokens * top_k)
    mean_prob = probs.mean(dim=0)
    return num_experts * torch.sum(fraction * mean_prob)


def router_z_loss(router_logits: torch.Tensor) -> torch.Tensor:
    """ST-MoE router z-loss ``mean(logsumexp(logits)^2)``: discourages large router logits."""
    if router_logits.numel() == 0:
        return router_logits.sum() * 0.0
    compute = torch.promote_types(router_logits.dtype, torch.float32)
    return torch.logsumexp(router_logits.to(compute), dim=-1).pow(2).mean()


def expert_utilization(load: torch.Tensor) -> dict[str, float]:
    """Summary statistics of expert load (``(E,)`` counts)."""
    counts = load.to(torch.float64)
    total = float(counts.sum())
    num_experts = counts.numel()
    if total == 0:
        return {"max_over_mean": 0.0, "normalized_entropy": 0.0, "unused_experts": float(num_experts)}
    fractions = counts / total
    nonzero = fractions[fractions > 0]
    entropy = float(-(nonzero * nonzero.log()).sum())
    return {
        "max_over_mean": float(counts.max() / counts.mean()),
        "normalized_entropy": entropy / math.log(num_experts) if num_experts > 1 else 1.0,
        "unused_experts": float((counts == 0).sum()),
    }


class AuxLossFreeBalancer:
    """Auxiliary-loss-free balancing (Wang et al., 2024; DeepSeek-V3).

    After each optimizer step, nudge each expert's ``selection_bias`` up if the expert was
    under-loaded and down if over-loaded: ``b_e += rate * sign(mean_load - load_e)``.
    This is a non-gradient update and must be called outside autograd by the trainer.
    """

    def __init__(self, update_rate: float = 1e-3) -> None:
        if update_rate < 0:
            raise ValueError("update_rate must be >= 0")
        self.update_rate = update_rate

    @torch.no_grad()
    def update(self, router: TopKRouter, load: torch.Tensor) -> None:
        load_f = load.to(router.selection_bias.device, torch.float32)
        router.selection_bias.add_(self.update_rate * torch.sign(load_f.mean() - load_f))
