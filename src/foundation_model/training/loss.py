"""Training objectives (pure functions of tensors; nothing here starts training).

* :func:`causal_lm_loss` — next-token cross-entropy with label shifting and ignore index.
* :func:`sft_labels` — supervised fine-tuning labels from the chat template's assistant mask.
* :func:`sequence_logprobs` — summed log-likelihood of label tokens (preference methods).
* :func:`dpo_loss` — Direct Preference Optimization (Rafailov et al., 2023).
* :func:`clipped_policy_loss` — PPO-style clipped surrogate (Schulman et al., 2017) for
  token-level RL with externally computed advantages (no rollout/reward system exists).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from foundation_model.core.errors import ShapeError

IGNORE_INDEX = -100


@dataclass
class LossOutput:
    loss: torch.Tensor
    num_tokens: int
    z_loss: torch.Tensor | None = None


def causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    z_loss_weight: float = 0.0,
    shift: bool = True,
) -> LossOutput:
    """Mean cross-entropy of predicting ``labels[t+1]`` from position ``t``.

    ``logits``: ``(B, T, V)``; ``labels``: ``(B, T)`` (usually the input IDs, with
    ``ignore_index`` on padding / prompt tokens).  Computed in float32.  The optional
    z-loss (``weight * mean(logsumexp^2)``; PaLM, Chowdhery et al., 2022) keeps the
    softmax normalizer near zero for stability.
    """
    if logits.dim() != 3 or labels.shape != logits.shape[:2]:
        raise ShapeError(f"expected logits (B, T, V) and labels (B, T); got {tuple(logits.shape)} / {tuple(labels.shape)}")
    if shift:
        logits, labels = logits[:, :-1], labels[:, 1:]
    flat_logits = logits.reshape(-1, logits.shape[-1]).float()
    flat_labels = labels.reshape(-1)
    valid = flat_labels != ignore_index
    count = int(valid.sum())
    if count == 0:
        zero = flat_logits.sum() * 0.0  # keeps the graph connected
        return LossOutput(zero, 0, None)
    loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index, reduction="sum") / count
    z = None
    if z_loss_weight > 0:
        lse = torch.logsumexp(flat_logits[valid], dim=-1)
        z = z_loss_weight * (lse**2).mean()
        loss = loss + z
    return LossOutput(loss, count, z)


def sft_labels(input_ids: torch.Tensor, assistant_mask: torch.Tensor, *, ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    """Labels that train only on assistant tokens (everything else -> ``ignore_index``)."""
    if input_ids.shape != assistant_mask.shape:
        raise ShapeError("input_ids and assistant_mask must have the same shape")
    return torch.where(assistant_mask.bool(), input_ids, torch.full_like(input_ids, ignore_index))


def sequence_logprobs(
    logits: torch.Tensor, labels: torch.Tensor, *, ignore_index: int = IGNORE_INDEX, shift: bool = True
) -> torch.Tensor:
    """Sum of label log-probabilities over non-ignored positions, per sequence ``(B,)``.

    ``shift=True``: ``labels`` are the input IDs (position ``t`` predicts ``labels[t+1]``).
    ``shift=False``: ``labels`` are already aligned with ``logits`` (as from ``training.data.collate``).
    """
    if shift:
        logits, labels = logits[:, :-1], labels[:, 1:]
    logits = logits.float()
    mask = labels != ignore_index
    safe = labels.masked_fill(~mask, 0)
    token_logps = torch.log_softmax(logits, dim=-1).gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(dim=-1)


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    reference_chosen: torch.Tensor,
    reference_rejected: torch.Tensor,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DPO loss and per-example implicit reward margins.

    ``L = -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))`` (optionally with
    conservative label smoothing).  Inputs are per-sequence summed log-probabilities.
    """
    if beta <= 0:
        raise ValueError("beta must be > 0")
    logits = beta * ((policy_chosen - reference_chosen) - (policy_rejected - reference_rejected))
    loss = -(1 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)
    return loss.mean(), logits.detach() / beta


def clipped_policy_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip: float = 0.2,
) -> torch.Tensor:
    """Token-level PPO clipped surrogate, averaged over ``mask`` (shapes ``(B, T)``)."""
    if not new_logprobs.shape == old_logprobs.shape == advantages.shape == mask.shape:
        raise ShapeError("all inputs must share shape (B, T)")
    ratio = torch.exp(new_logprobs - old_logprobs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * advantages
    objective = torch.minimum(unclipped, clipped)
    weights = mask.float()
    return -(objective * weights).sum() / weights.sum().clamp_min(1.0)
