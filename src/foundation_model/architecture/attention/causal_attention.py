"""Causal attention masks shared by every attention layer.

Index conventions
-----------------
Masks are built in *cache-slot space*: key slot ``j`` is the ``j``-th entry of the (possibly
cached) key sequence of length ``kv_len``; the ``q_len`` new queries occupy slots
``kv_len - q_len .. kv_len - 1``.  A query in slot ``i`` may attend key slot ``j`` iff

* ``j <= i``                              (causality — no future-token leakage),
* ``i - j < sliding_window``              (local layers only),
* ``key_padding_mask[b, j]`` is true      (padding keys are never attended).

With left padding the slot distance between two real tokens equals their position distance,
so sliding windows remain exact for batched generation.

Rows in which *no* key is admissible (only possible for padding queries) are fully
un-masked; otherwise softmax would produce NaNs.  Outputs at padding positions are never used.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from foundation_model.core.errors import ShapeError


@dataclass(frozen=True)
class AttentionMask:
    """Mask specification for one forward pass and one attention kind.

    ``mask`` is ``None`` or a boolean tensor broadcastable to ``(B, H, q_len, kv_len)`` with
    ``True`` meaning "may attend".  ``is_causal`` asks the kernel to apply its own causal mask
    and is only used when ``q_len == kv_len`` and ``mask is None``.
    """

    mask: torch.Tensor | None
    is_causal: bool
    q_len: int
    kv_len: int


def build_attention_mask(
    batch_size: int,
    q_len: int,
    kv_len: int,
    *,
    device: torch.device,
    key_padding_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
    force_explicit: bool = False,
) -> AttentionMask:
    """Create the :class:`AttentionMask` for ``q_len`` new queries over ``kv_len`` keys.

    ``key_padding_mask`` has shape ``(B, kv_len)`` with 1/True for real tokens.  When no
    padding or window applies, the cheap kernel-native causal path is used.
    """
    if q_len < 1 or kv_len < q_len:
        raise ShapeError(f"invalid attention geometry q_len={q_len}, kv_len={kv_len}")
    if key_padding_mask is not None and tuple(key_padding_mask.shape) != (batch_size, kv_len):
        raise ShapeError(
            f"attention_mask must have shape (batch, past + seq) = {(batch_size, kv_len)}, "
            f"got {tuple(key_padding_mask.shape)}"
        )
    window_active = sliding_window is not None and kv_len > sliding_window
    if key_padding_mask is None and not window_active and not force_explicit:
        if q_len == kv_len:
            return AttentionMask(mask=None, is_causal=q_len > 1, q_len=q_len, kv_len=kv_len)
        if q_len == 1:  # a single new query may attend every cached key
            return AttentionMask(mask=None, is_causal=False, q_len=q_len, kv_len=kv_len)

    past = kv_len - q_len
    query_slots = torch.arange(past, kv_len, device=device).unsqueeze(-1)
    key_slots = torch.arange(kv_len, device=device).unsqueeze(0)
    allowed = key_slots <= query_slots
    if sliding_window is not None:
        allowed = allowed & ((query_slots - key_slots) < sliding_window)
    allowed = allowed.view(1, 1, q_len, kv_len)
    if key_padding_mask is not None:
        allowed = allowed & key_padding_mask.to(device=device, dtype=torch.bool).view(batch_size, 1, 1, kv_len)
    empty_rows = ~allowed.any(dim=-1, keepdim=True)
    allowed = allowed | empty_rows
    return AttentionMask(mask=allowed, is_causal=False, q_len=q_len, kv_len=kv_len)


def dense_causal_mask(q_len: int, kv_len: int, device: torch.device | None = None) -> torch.Tensor:
    """Bottom-right-aligned boolean causal mask of shape ``(q_len, kv_len)``."""
    return torch.ones(q_len, kv_len, dtype=torch.bool, device=device).tril(diagonal=kv_len - q_len)
