"""Sequence post-processing: special-token wrapping, truncation and batch padding.

These helpers are pure Python (no torch) so they can be used by the data pipeline, the
inference engine and the API alike.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Side = Literal["left", "right"]


def wrap(ids: Sequence[int], *, bos_id: int | None = None, eos_id: int | None = None) -> list[int]:
    """Prepend ``bos_id`` / append ``eos_id`` when given."""
    out = list(ids)
    if bos_id is not None:
        out.insert(0, bos_id)
    if eos_id is not None:
        out.append(eos_id)
    return out


def truncate(ids: Sequence[int], max_length: int, *, side: Side = "left", keep_prefix: int = 0) -> list[int]:
    """Shorten ``ids`` to ``max_length`` tokens.

    ``side="left"`` drops the oldest tokens (appropriate for prompts: the most recent
    context is kept); ``keep_prefix`` protects the first ``n`` tokens (e.g. BOS + system
    prompt) from left truncation.
    """
    if max_length < 0:
        raise ValueError("max_length must be >= 0")
    if keep_prefix < 0 or keep_prefix > max_length:
        raise ValueError("keep_prefix must be in [0, max_length]")
    seq = list(ids)
    if len(seq) <= max_length:
        return seq
    if side == "right":
        return seq[:max_length]
    tail = max_length - keep_prefix
    return seq[:keep_prefix] + (seq[len(seq) - tail :] if tail else [])


@dataclass
class PaddedBatch:
    """Padded token IDs and their attention mask (1 = real token)."""

    input_ids: list[list[int]]
    attention_mask: list[list[int]]
    lengths: list[int]
    padding_side: Side

    @property
    def max_length(self) -> int:
        return len(self.input_ids[0]) if self.input_ids else 0


def pad_batch(
    sequences: Sequence[Sequence[int]],
    pad_id: int,
    *,
    side: Side = "left",
    max_length: int | None = None,
    pad_to_multiple_of: int | None = None,
) -> PaddedBatch:
    """Pad sequences to a common length.

    Left padding is the default because autoregressive generation appends new tokens on
    the right; with left padding every row's last position is a real token.
    """
    if not sequences:
        return PaddedBatch([], [], [], side)
    lengths = [len(s) for s in sequences]
    target = max(lengths) if max_length is None else max_length
    if max(lengths) > target:
        raise ValueError(f"sequence of length {max(lengths)} exceeds max_length={target}; truncate first")
    if pad_to_multiple_of:
        target = -(-target // pad_to_multiple_of) * pad_to_multiple_of
    ids, mask = [], []
    for seq in sequences:
        pad = target - len(seq)
        if side == "left":
            ids.append([pad_id] * pad + list(seq))
            mask.append([0] * pad + [1] * len(seq))
        else:
            ids.append(list(seq) + [pad_id] * pad)
            mask.append([1] * len(seq) + [0] * pad)
    return PaddedBatch(ids, mask, lengths, side)
