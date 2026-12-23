"""Perplexity over token sequences with a sliding window.

For sequences longer than the window, the window advances by ``stride`` and only the
tokens not already scored contribute (the standard strided evaluation), so every token
after the first is scored exactly once, with at least ``window - stride`` tokens of
context once the first window has been passed.  ``stride`` must be smaller than
``window``: consecutive windows then overlap, so the first token of a window is always
predicted by an earlier one (with ``stride == window`` it would be skipped).

Sanity reference: an untrained model with near-uniform predictions has perplexity close
to the vocabulary size.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from foundation_model.evaluation.statistics import bootstrap_interval


@dataclass
class PerplexityResult:
    nll_per_token: float
    perplexity: float
    num_tokens: int
    ci_low: float
    ci_high: float  # 95% bootstrap CI of perplexity (resampling sequences)


def _check_window(window: int, stride: int) -> None:
    if window < 2 or not 0 < stride < window:
        raise ValueError(f"need window >= 2 and 0 < stride < window (got window={window}, stride={stride})")


@torch.inference_mode()
def sequence_nll(model: torch.nn.Module, ids: Sequence[int], *, window: int, stride: int, device: torch.device) -> tuple[float, int]:
    """Summed negative log-likelihood and number of scored tokens for one sequence."""
    _check_window(window, stride)
    total, scored, prev_end = 0.0, 0, 0
    tokens = torch.tensor(list(ids), dtype=torch.long, device=device)
    n = tokens.numel()
    if n < 2:
        return 0.0, 0
    begin = 0
    while True:
        end = min(begin + window, n)
        chunk = tokens[begin:end].unsqueeze(0)
        logits = model(chunk).logits.float()  # (1, L, V)
        logprobs = torch.log_softmax(logits[0, :-1], dim=-1)
        targets = chunk[0, 1:]
        token_lp = logprobs.gather(-1, targets[:, None]).squeeze(-1)
        first_new = max(prev_end - begin - 1, 0)  # skip targets already scored
        total -= float(token_lp[first_new:].sum())
        scored += int(token_lp[first_new:].numel())
        prev_end = end
        if end == n:
            break
        begin += stride
    return total, scored


def evaluate_perplexity(
    model: torch.nn.Module, sequences: Sequence[Sequence[int]], *, window: int | None = None, stride: int | None = None
) -> PerplexityResult:
    config: Any = model.config  # a FoundationLM (any module with a ``config.max_seq_len``)
    max_len = int(config.max_seq_len)
    window = min(window or max_len, max_len)
    stride = stride or max(window // 2, 1)
    _check_window(window, stride)
    device = next(model.parameters()).device
    model.eval()
    per_seq = [sequence_nll(model, s, window=window, stride=stride, device=device) for s in sequences]
    nll = sum(t for t, _ in per_seq)
    count = sum(c for _, c in per_seq)
    if count == 0:
        raise ValueError("no tokens to score (sequences need at least 2 tokens)")
    weights = [(t, c) for t, c in per_seq if c]

    def ppl_of(sample_idx):  # type: ignore[no-untyped-def]
        tot = sum(weights[int(i)][0] for i in sample_idx)
        cnt = sum(weights[int(i)][1] for i in sample_idx)
        return math.exp(tot / cnt)

    lo, hi = bootstrap_interval(list(range(len(weights))), ppl_of, num_resamples=200)
    return PerplexityResult(nll / count, math.exp(nll / count), count, lo, hi)
