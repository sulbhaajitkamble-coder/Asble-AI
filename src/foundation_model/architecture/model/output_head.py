"""Language-model output head and logit inspection utilities.

The head maps final hidden states ``(B, T, d)`` to vocabulary logits ``(B, T, V)``.  It
never applies softmax: probabilities are computed only where they are needed (sampling,
evaluation), which keeps the forward pass numerically clean for cross-entropy losses.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from foundation_model.architecture.cpu_math import Linear, linear
from foundation_model.core.errors import ShapeError


def soft_cap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """Smoothly bound logits to ``(-cap, cap)``: ``cap * tanh(logits / cap)``."""
    return cap * torch.tanh(logits / cap)


class LMHead(nn.Module):
    """Linear vocabulary projection with optional weight tying, scaling and soft-capping.

    With ``tied=True`` the head owns no weight: the caller passes the token-embedding matrix
    at call time.  This keeps a single tensor in the state dict and cannot be "untied" by
    device moves or meta-device materialization.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        *,
        tied: bool,
        logit_scale: float = 1.0,
        softcap: float | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.tied = tied
        self.logit_scale = logit_scale
        self.softcap = softcap
        self.proj = None if tied else Linear(hidden_size, vocab_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, tied_weight: torch.Tensor | None = None) -> torch.Tensor:
        """Return logits in at least float32 (float64 models keep float64)."""
        if hidden_states.shape[-1] != self.hidden_size:
            raise ShapeError(f"LM head expected last dim {self.hidden_size}, got {tuple(hidden_states.shape)}")
        if self.proj is not None:
            logits = self.proj(hidden_states)
        else:
            if tied_weight is None:
                raise ValueError("tied LM head requires the embedding weight")
            if tuple(tied_weight.shape) != (self.vocab_size, self.hidden_size):
                raise ShapeError(f"tied weight has shape {tuple(tied_weight.shape)}")
            logits = linear(hidden_states, tied_weight)
        logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale
        if self.softcap is not None:
            logits = soft_cap(logits, self.softcap)
        return logits

    def extra_repr(self) -> str:
        return (
            f"hidden={self.hidden_size}, vocab={self.vocab_size}, tied={self.tied}, "
            f"logit_scale={self.logit_scale}, softcap={self.softcap}"
        )


@torch.no_grad()
def inspect_logits(logits: torch.Tensor, top_k: int = 10, decode: Any = None) -> dict[str, Any]:
    """Summarize a single next-token distribution (``(V,)`` logits) for debugging.

    Returns entropy (nats), the top-``k`` tokens with probabilities, and basic statistics.
    ``decode`` may be a callable ``id -> str`` (e.g. a tokenizer's ``id_to_token``).
    """
    if logits.dim() != 1:
        raise ShapeError(f"inspect_logits expects a 1-D logits vector, got {tuple(logits.shape)}")
    values = logits.float()
    log_probs = torch.log_softmax(values, dim=-1)
    probs = log_probs.exp()
    entropy = float(-(probs * log_probs).sum())
    k = min(top_k, values.numel())
    top = torch.topk(probs, k)
    tokens = []
    for prob, idx in zip(top.values.tolist(), top.indices.tolist(), strict=True):
        entry: dict[str, Any] = {"id": idx, "prob": prob, "logit": float(values[idx])}
        if decode is not None:
            entry["token"] = decode(idx)
        tokens.append(entry)
    return {
        "vocab_size": values.numel(),
        "entropy_nats": entropy,
        "max_entropy_nats": float(torch.log(torch.tensor(float(values.numel())))),
        "logit_mean": float(values.mean()),
        "logit_std": float(values.std()) if values.numel() > 1 else 0.0,
        "logit_max": float(values.max()),
        "logit_min": float(values.min()),
        "top": tokens,
    }
