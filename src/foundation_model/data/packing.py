"""Token packing and on-disk token shards.

Pre-training packs documents back to back, each terminated by EOS, then cuts fixed windows
of ``seq_len + 1`` tokens (inputs are ``window[:-1]``, targets ``window[1:]``).

Shards are flat little-endian ``uint32`` arrays (``.bin``) with a JSON sidecar; readers
memory-map them, so datasets far larger than RAM can be streamed.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from foundation_model.core.errors import DatasetError

SHARD_DTYPE = np.dtype("<u4")


def pack_documents(documents: Iterable[Sequence[int]], *, seq_len: int, eos_id: int, drop_remainder: bool = True) -> Iterator[list[int]]:
    """Yield windows of ``seq_len + 1`` tokens from EOS-joined documents."""
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    window = seq_len + 1
    buffer: list[int] = []
    for doc in documents:
        buffer.extend(doc)
        buffer.append(eos_id)
        while len(buffer) >= window:
            yield buffer[:window]
            buffer = buffer[seq_len:]  # one-token overlap keeps every target supervised once
    if buffer and not drop_remainder and len(buffer) > 1:
        yield buffer


def write_token_shard(path: str | Path, tokens: Sequence[int] | np.ndarray, *, vocab_size: int, metadata: dict | None = None) -> Path:
    array = np.asarray(tokens, dtype=np.int64)
    if array.size and (array.min() < 0 or array.max() >= vocab_size):
        raise DatasetError("token ids outside the vocabulary")
    out = Path(path).with_suffix(".bin")
    out.parent.mkdir(parents=True, exist_ok=True)
    array.astype(SHARD_DTYPE).tofile(out)
    sidecar = {"num_tokens": int(array.size), "dtype": "uint32-le", "vocab_size": vocab_size, **(metadata or {})}
    out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return out


class TokenShard:
    """Memory-mapped token shard with random access to training windows."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).with_suffix(".bin")
        meta_path = self.path.with_suffix(".json")
        if not self.path.is_file() or not meta_path.is_file():
            raise DatasetError(f"token shard {self.path} (or its .json sidecar) is missing")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.tokens = np.memmap(self.path, dtype=SHARD_DTYPE, mode="r")
        if self.tokens.size != self.meta["num_tokens"]:
            raise DatasetError(f"{self.path}: size does not match its sidecar")

    def __len__(self) -> int:
        return int(self.tokens.size)

    def num_windows(self, seq_len: int) -> int:
        return max((len(self) - 1) // seq_len, 0)

    def window(self, index: int, seq_len: int) -> np.ndarray:
        if not 0 <= index < self.num_windows(seq_len):
            raise IndexError(index)
        start = index * seq_len
        return np.asarray(self.tokens[start : start + seq_len + 1], dtype=np.int64)
