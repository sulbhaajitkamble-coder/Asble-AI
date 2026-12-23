"""Key/value caches for autoregressive decoding.

Shapes: keys and values are stored per layer as ``(B, H_kv, T, D)`` *after* rotary embedding,
so cached entries never need re-rotation.

* :class:`DynamicKVCache` grows by concatenation; simple and memory-proportional.
* :class:`StaticKVCache` pre-allocates ``max_length`` slots per layer; no re-allocation during
  decoding and a predictable memory footprint (a prerequisite for CUDA-graph style
  optimizations later).

Sliding-window layers currently keep their full history and enforce the window through the
attention mask; window-bounded eviction is a planned memory optimization (see ROADMAP).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from foundation_model.core.errors import ResourceLimitError, ShapeError


class KVCache(ABC):
    """Abstract per-layer key/value store."""

    def __init__(self, num_layers: int) -> None:
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.num_layers = num_layers

    def _check_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")

    @abstractmethod
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append ``key``/``value`` (``(B, H_kv, T_new, D)``) and return the full history."""

    @abstractmethod
    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Number of cached positions for ``layer_idx``."""

    @abstractmethod
    def crop(self, length: int) -> None:
        """Discard cached positions ``>= length`` (e.g. to roll back speculative tokens)."""

    @abstractmethod
    def reorder(self, batch_indices: torch.Tensor) -> None:
        """Select / reorder batch rows (beam search, dropping finished sequences)."""

    @abstractmethod
    def reset(self) -> None:
        """Remove all cached state."""

    @abstractmethod
    def memory_bytes(self) -> int:
        """Bytes currently held by cache tensors."""

    @property
    def max_length(self) -> int | None:
        """Maximum number of positions, or ``None`` if unbounded."""
        return None


class DynamicKVCache(KVCache):
    """Cache that grows by concatenation along the sequence dimension."""

    def __init__(self, num_layers: int) -> None:
        super().__init__(num_layers)
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers

    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._check_layer(layer_idx)
        if key.shape != value.shape or key.dim() != 4:
            raise ShapeError(f"key/value must share a 4-D shape, got {tuple(key.shape)} / {tuple(value.shape)}")
        cached_k, cached_v = self.keys[layer_idx], self.values[layer_idx]
        if cached_k is None or cached_v is None:
            self.keys[layer_idx], self.values[layer_idx] = key, value
        else:
            if cached_k.shape[0] != key.shape[0] or cached_k.shape[1] != key.shape[1] or cached_k.shape[3] != key.shape[3]:
                raise ShapeError(f"cache shape {tuple(cached_k.shape)} incompatible with update {tuple(key.shape)}")
            self.keys[layer_idx] = torch.cat((cached_k, key), dim=2)
            self.values[layer_idx] = torch.cat((cached_v, value), dim=2)
        return self.keys[layer_idx], self.values[layer_idx]  # type: ignore[return-value]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        self._check_layer(layer_idx)
        cached = self.keys[layer_idx]
        return 0 if cached is None else int(cached.shape[2])

    def crop(self, length: int) -> None:
        if length < 0:
            raise ValueError("length must be >= 0")
        for i in range(self.num_layers):
            k, v = self.keys[i], self.values[i]
            if k is not None and v is not None and k.shape[2] > length:
                self.keys[i], self.values[i] = k[:, :, :length], v[:, :, :length]

    def reorder(self, batch_indices: torch.Tensor) -> None:
        for i in range(self.num_layers):
            k, v = self.keys[i], self.values[i]
            if k is not None and v is not None:
                idx = batch_indices.to(k.device)
                self.keys[i], self.values[i] = k.index_select(0, idx), v.index_select(0, idx)

    def reset(self) -> None:
        self.keys = [None] * self.num_layers
        self.values = [None] * self.num_layers

    def memory_bytes(self) -> int:
        total = 0
        for k, v in zip(self.keys, self.values, strict=True):
            if k is not None and v is not None:
                total += k.numel() * k.element_size() + v.numel() * v.element_size()
        return total


class StaticKVCache(KVCache):
    """Pre-allocated cache with a fixed capacity of ``max_length`` positions per layer."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_length: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(num_layers)
        if min(batch_size, num_kv_heads, head_dim, max_length) < 1:
            raise ValueError("StaticKVCache dimensions must all be >= 1")
        shape = (batch_size, num_kv_heads, max_length, head_dim)
        self._capacity = max_length
        self.keys = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.values = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.lengths = [0] * num_layers

    @property
    def max_length(self) -> int:
        return self._capacity

    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._check_layer(layer_idx)
        buf_k, buf_v = self.keys[layer_idx], self.values[layer_idx]
        if key.shape != value.shape or key.dim() != 4:
            raise ShapeError("key/value must share a 4-D shape")
        if (key.shape[0], key.shape[1], key.shape[3]) != (buf_k.shape[0], buf_k.shape[1], buf_k.shape[3]):
            raise ShapeError(f"update {tuple(key.shape)} incompatible with static cache {tuple(buf_k.shape)}")
        start, new = self.lengths[layer_idx], key.shape[2]
        if start + new > self._capacity:
            raise ResourceLimitError(
                f"StaticKVCache overflow: {start} cached + {new} new > capacity {self._capacity}"
            )
        buf_k[:, :, start : start + new] = key.to(buf_k.dtype)
        buf_v[:, :, start : start + new] = value.to(buf_v.dtype)
        self.lengths[layer_idx] = start + new
        end = start + new
        return buf_k[:, :, :end], buf_v[:, :, :end]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        self._check_layer(layer_idx)
        return self.lengths[layer_idx]

    def crop(self, length: int) -> None:
        if length < 0:
            raise ValueError("length must be >= 0")
        self.lengths = [min(n, length) for n in self.lengths]

    def reorder(self, batch_indices: torch.Tensor) -> None:
        for i in range(self.num_layers):
            idx = batch_indices.to(self.keys[i].device)
            self.keys[i] = self.keys[i].index_select(0, idx)
            self.values[i] = self.values[i].index_select(0, idx)

    def reset(self) -> None:
        self.lengths = [0] * self.num_layers

    def memory_bytes(self) -> int:
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in zip(self.keys, self.values, strict=True))
