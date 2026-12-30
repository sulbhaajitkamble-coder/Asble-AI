"""A from-scratch reader and writer for the ``safetensors`` weight format.

The format (https://github.com/huggingface/safetensors) is plain data, never code::

    [8 bytes]  N: little-endian unsigned 64-bit length of the header
    [N bytes]  UTF-8 JSON object:
                 "<tensor name>": {"dtype": "BF16", "shape": [d0, d1, ...],
                                   "data_offsets": [begin, end]}
                 "__metadata__": {"<str>": "<str>"}            (optional)
    [rest]     the tensor bytes, little-endian, row-major; offsets count from here

Unlike ``torch.load`` of a pickle, reading this format cannot execute anything, which is
why it is the preferred way to accept weights published by others.  The reader still
treats the file as untrusted input and validates it completely before touching any tensor:
header size, JSON shape, dtypes, shapes, that every tensor's byte range has exactly the
size its shape and dtype imply, and that the ranges tile the data section without gaps or
overlaps (as the specification requires).

Tensors are memory-mapped copy-on-write: nothing is read until a tensor is used, writing
to a tensor never modifies the file, and the page cache is shared between processes.

This module exists because the ``safetensors`` package is not installed in this project's
environment; it implements the published format and nothing else.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from foundation_model.core.errors import CheckpointError

__all__ = [
    "MAX_HEADER_BYTES",
    "SafetensorsHeader",
    "TensorInfo",
    "load_file",
    "read_header",
    "save_file",
]

MAX_HEADER_BYTES = 100 * 1024 * 1024  # the reference implementation's limit
_ALIGN = 8  # the data section starts on this boundary in files without quantized weights
_QUANTIZED_ALIGN = 64  # and on this one in files with int8 / uint8 tensors (CPU kernels need it)

# safetensors dtype -> (torch dtype, numpy dtype used to map the raw bytes)
_DTYPES: dict[str, tuple[torch.dtype, np.dtype[Any]]] = {
    "F64": (torch.float64, np.dtype("<f8")),
    "F32": (torch.float32, np.dtype("<f4")),
    "F16": (torch.float16, np.dtype("<f2")),
    "BF16": (torch.bfloat16, np.dtype("<u2")),  # numpy has no bfloat16: map as uint16, then view
    "I64": (torch.int64, np.dtype("<i8")),
    "I32": (torch.int32, np.dtype("<i4")),
    "I16": (torch.int16, np.dtype("<i2")),
    "I8": (torch.int8, np.dtype("i1")),
    "U8": (torch.uint8, np.dtype("u1")),
    "BOOL": (torch.bool, np.dtype("?")),
}
_TORCH_TO_NAME = {torch_dtype: name for name, (torch_dtype, _np) in _DTYPES.items()}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int  # byte offset within the data section
    end: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


@dataclass
class SafetensorsHeader:
    path: Path
    data_start: int  # absolute file offset of the data section
    tensors: dict[str, TensorInfo]
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors.values())

    def num_parameters(self) -> int:
        return sum(t.numel for t in self.tensors.values())


def _fail(path: Path, message: str) -> CheckpointError:
    return CheckpointError(f"{path.name}: not a valid safetensors file: {message}")


def read_header(path: str | Path) -> SafetensorsHeader:
    """Parse and fully validate the header of a ``.safetensors`` file (no tensor data is read)."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"{path} does not exist")
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise _fail(path, "file is shorter than the 8-byte header length")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len < 2 or header_len > MAX_HEADER_BYTES:
            raise _fail(path, f"header length {header_len} is outside [2, {MAX_HEADER_BYTES}]")
        if 8 + header_len > file_size:
            raise _fail(path, "header length runs past the end of the file")
        raw = handle.read(header_len)
    try:
        text = raw.decode("utf-8")
        data = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _fail(path, f"header is not UTF-8 JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise _fail(path, "header is not a JSON object")
    data_start = 8 + header_len
    data_len = file_size - data_start

    metadata: dict[str, str] = {}
    tensors: dict[str, TensorInfo] = {}
    for name, entry in data.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in entry.items()):
                raise _fail(path, "__metadata__ must map strings to strings")
            metadata = dict(entry)
            continue
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise _fail(path, f"tensor {name!r} must have exactly dtype, shape and data_offsets")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if dtype not in _DTYPES:
            raise _fail(path, f"tensor {name!r} has unsupported dtype {dtype!r}")
        if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            raise _fail(path, f"tensor {name!r} has an invalid shape {shape!r}")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)):
            raise _fail(path, f"tensor {name!r} has invalid data_offsets {offsets!r}")
        begin, end = offsets
        if not 0 <= begin <= end <= data_len:
            raise _fail(path, f"tensor {name!r} byte range [{begin}, {end}) is outside the data section ({data_len} bytes)")
        info = TensorInfo(name, dtype, tuple(shape), begin, end)
        if info.nbytes != info.numel * _DTYPES[dtype][1].itemsize:
            raise _fail(path, f"tensor {name!r}: {info.nbytes} bytes do not match shape {shape} of {dtype}")
        tensors[name] = info

    cursor = 0
    for info in sorted(tensors.values(), key=lambda t: (t.begin, t.end)):
        if info.begin != cursor:
            kind = "overlaps another tensor" if info.begin < cursor else "leaves a gap before it"
            raise _fail(path, f"tensor {info.name!r} {kind} (offset {info.begin}, expected {cursor})")
        cursor = info.end
    if cursor != data_len:
        raise _fail(path, f"tensors cover {cursor} bytes but the data section has {data_len}")
    return SafetensorsHeader(path=path, data_start=data_start, tensors=tensors, metadata=metadata)


def load_file(
    path: str | Path,
    *,
    names: Iterable[str] | None = None,
    device: str | torch.device = "cpu",
    header: SafetensorsHeader | None = None,
) -> dict[str, torch.Tensor]:
    """Load tensors (all, or only ``names``) from a validated ``.safetensors`` file.

    On the CPU the tensors are copy-on-write views of a memory map; on another device they
    are copied there.
    """
    header = header or read_header(path)
    wanted = list(header.tensors) if names is None else list(names)
    missing = [n for n in wanted if n not in header.tensors]
    if missing:
        raise CheckpointError(f"{header.path.name} has no tensors named {missing[:5]}")
    target = torch.device(device)
    out: dict[str, torch.Tensor] = {}
    if not wanted:
        return out
    data_len = header.path.stat().st_size - header.data_start
    if data_len == 0:  # np.memmap cannot map zero bytes; every tensor is empty
        for name in wanted:
            info = header.tensors[name]
            out[name] = torch.empty(info.shape, dtype=_DTYPES[info.dtype][0], device=target)
        return out
    raw = np.memmap(header.path, dtype=np.uint8, mode="c", offset=header.data_start, shape=(data_len,))
    for name in wanted:
        info = header.tensors[name]
        torch_dtype, np_dtype = _DTYPES[info.dtype]
        if info.numel == 0:
            tensor = torch.empty(info.shape, dtype=torch_dtype)
        else:
            array = raw[info.begin:info.end].view(np_dtype).reshape(info.shape)
            tensor = torch.from_numpy(array)
            if info.dtype == "BF16":
                tensor = tensor.view(torch.bfloat16)
        out[name] = tensor if target.type == "cpu" else tensor.to(target)
    return out


def _tensor_bytes(tensor: torch.Tensor) -> np.ndarray:
    flat = tensor.detach().to("cpu").contiguous().reshape(-1)
    if flat.dtype == torch.bfloat16:
        flat = flat.view(torch.int16)
    if flat.dtype == torch.bool:
        return flat.numpy().view(np.uint8)
    array = flat.numpy()
    if array.dtype.byteorder == ">":  # pragma: no cover - big-endian hosts only
        array = array.byteswap().view(array.dtype.newbyteorder("<"))
    return array.view(np.uint8)


def layout_alignment(dtypes: Iterable[str]) -> int:
    """The boundary a file's data section and tensors are aligned to, from its safetensors dtypes.

    A file with int8 or uint8 tensors (quantized weights) uses 64 bytes, as PyTorch's int8 kernel
    needs aligned weights.  Any other file keeps the 8-byte layout of earlier versions, so a bf16
    import stays byte-identical to one made before (an adapter recognises its base by the file's
    SHA-256)."""
    return _QUANTIZED_ALIGN if any(d in ("I8", "U8") for d in dtypes) else _ALIGN


def tensor_order(sizes: Mapping[str, int], align: int) -> list[str]:
    """The order tensors are written in, from their sizes in bytes.  The 8-byte layout keeps the
    earlier writer's order (sorted names).  A wider alignment puts the tensors whose size is a whole
    multiple of it first, then the rest, each group sorted by name: starting from an aligned data
    section, every tensor of the first group (in a real model, all of them) then starts aligned."""
    if align <= _ALIGN:
        return sorted(sizes)
    return sorted(sizes, key=lambda name: (sizes[name] % align != 0, name))


def padded_header(entries: Mapping[str, Any], align: int) -> bytes:
    """The JSON header, padded with spaces (which the format allows) so the data section, which
    follows the 8-byte length and the header, starts on an ``align``-byte boundary."""
    header = json.dumps(entries, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return header + b" " * (-(8 + len(header)) % align)


def save_file(tensors: Mapping[str, torch.Tensor], path: str | Path, metadata: Mapping[str, str] | None = None) -> Path:
    """Write ``tensors`` to ``path`` in safetensors format (atomically, via a temporary file).

    Tensors sharing storage (e.g. tied weights) must be passed once.  The data section and every
    tensor whose size is a whole multiple of the alignment (:func:`layout_alignment`: 64 bytes in
    a file with quantized weights, 8 otherwise) start on such a boundary, in the file and in memory
    when it is mapped.  Equal inputs give byte-identical files.
    """
    path = Path(path)
    entries: dict[str, Any] = {}
    if metadata:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise CheckpointError("safetensors metadata must map strings to strings")
        entries["__metadata__"] = dict(metadata)
    for name, tensor in tensors.items():
        if tensor.dtype not in _TORCH_TO_NAME:
            raise CheckpointError(f"tensor {name!r} has dtype {tensor.dtype}, which safetensors cannot store here")
    align = layout_alignment(_TORCH_TO_NAME[tensor.dtype] for tensor in tensors.values())
    offset = 0
    order = tensor_order({name: tensor.numel() * tensor.element_size() for name, tensor in tensors.items()}, align)
    for name in order:
        tensor = tensors[name]
        if name == "__metadata__":
            raise CheckpointError("'__metadata__' is reserved and cannot name a tensor")
        if tensor.dtype not in _TORCH_TO_NAME:
            raise CheckpointError(f"tensor {name!r} has dtype {tensor.dtype}, which safetensors cannot store here")
        nbytes = tensor.numel() * tensor.element_size()
        entries[name] = {"dtype": _TORCH_TO_NAME[tensor.dtype], "shape": list(tensor.shape),
                         "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header = padded_header(entries, align)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header)))
        handle.write(header)
        for name in order:
            if tensors[name].numel():
                handle.write(_tensor_bytes(tensors[name]).data)
    tmp.replace(path)
    return path
