"""Weight-only quantized linear layers for CPU inference: int8 per output row, int4 per group.

Quantization makes bigger models fit in less memory: a weight takes one byte (int8) or half a
byte (int4) instead of two (bf16).  Only the weights of linear layers are quantized; inputs,
outputs, embeddings and norms keep their floating-point precision.

Stored format (one group of entries per original ``<prefix>.weight``; a bias stays
``<prefix>.bias`` in floating point):

``int8``  ``<prefix>.qweight``  I8   ``[out, in]``   ``round(w / s)`` with ``s = max|w_row| / 127``
          ``<prefix>.scales``   BF16 ``[out]``        ``s`` per output row
``int4``  ``<prefix>.qweight``  U8   ``[out, in/2]`` two 4-bit codes per byte, low nibble first
          ``<prefix>.qparams``  BF16 ``[in/g, out, 2]`` ``(scale, zero)`` per group of ``g``
          inputs; a weight is ``(code - 8) * scale + zero``

The int4 file layout is portable.  PyTorch's fast CPU kernel wants a packed layout that
depends on the CPU's instruction set (AVX-512, AVX2, ...), so it is built when the model is
loaded (:meth:`QuantizedLinear.prepare`), in row blocks to bound the temporary memory, and is
never written to disk.  A checkpoint therefore loads correctly on any machine.  Once it is built,
the packed copy is the only one a layer reads: block products decode their codes from it, after
``prepare`` checked that the decoding reproduces every code of the stored copy, and the loader
gives back the memory of the stored copy's file pages
(:func:`foundation_model.core.file_pages.release_file_pages`), so the weights are held once.  A
layer whose packed layout is not one of the known ones (``_INT4_LAYOUTS``) reads the stored copy,
and holds both.

Kernels: ``torch.ops.aten._weight_int8pack_mm`` and ``_weight_int4pack_mm_for_cpu`` serve
generation (a few tokens per call, where reading the weights dominates).  Their cost grows with
every token of a call, so for many tokens at once (reading a prompt) the weight is instead
dequantized one block of output rows at a time, into a buffer that each thread reuses, and each
block is multiplied with an ordinary matrix product, whose cost per token is far lower.  The
dequantized values are exactly those of :meth:`QuantizedLinear.dequantized_weight`, and no copy
of the whole weight is made.  On a CPU without native bf16 math the blocks are float32, which
multiplies faster there (:func:`foundation_model.architecture.cpu_math.work_dtype`).  ``_INT8_KERNEL_ROWS`` and ``_INT4_KERNEL_ROWS`` are the token counts
up to which the kernels are used; above them the block product is.  When gradients flow to the
input (an adapter trained on a quantized copy), the whole weight is dequantized for the call
instead, as neither the kernels nor the block product have gradients.

The int8 kernel's AVX-512 code reads with aligned vector loads and crashes the process
(a segmentation fault, measured with torch 2.16) unless its input starts on a 32-byte boundary
and, for 4 or more tokens, its weight on a 16-byte one.  Weights are mapped straight from the
checkpoint file, whose older copies align tensors to 8 bytes only, so the input is copied to an
aligned buffer when needed and a weight that is not aligned is read block by block for 4 or more
tokens (:meth:`QuantizedLinear._int8_kernel_fits`).  The AVX2 and plain code paths need neither.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from foundation_model.architecture.cpu_math import SCRATCH, work_dtype
from foundation_model.core.errors import CheckpointError, ConfigError
from foundation_model.core.file_pages import release_file_pages

__all__ = [
    "QUANT_METHODS",
    "PreparedInt4",
    "QuantSpec",
    "QuantizedLinear",
    "apply_quantization",
    "dequantize_int4",
    "dequantize_int8",
    "int4_group_size_for",
    "prepare_quantized",
    "quantize_int4",
    "quantize_int8",
    "quantize_state_dict",
    "quantize_weight",
    "quantized_entry_shapes",
    "quantized_module_names",
]

QUANT_METHODS = ("int8", "int4")
INT4_GROUP_SIZES = (32, 64, 128, 256)
_INT8_KERNEL_ROWS = 16  # at most this many rows (tokens) per call use the int8 kernel; more go block by block
_INT8_ANY_ALIGNMENT_ROWS = 3  # up to this many rows the int8 kernel reads a weight at any address
_INT4_KERNEL_ROWS = 48  # the same for the int4 kernel
_BLOCK_WEIGHTS = 1 << 22  # weights dequantized at a time for a block product (8 MB in bf16)
_INT4_STEP_WEIGHTS = 1 << 20  # int4: weights dequantized in float32 at a time inside a block (4 MB)
_ROW_BLOCK = 4096  # rows quantized / repacked at a time (a multiple of every kernel block size)
_INT4_CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8)


@dataclass(frozen=True)
class QuantSpec:
    """How a checkpoint's linear layers are quantized (recorded in its metadata)."""

    method: str
    group_size: int = 0  # int4: preferred inputs per group (a smaller one is used where it does not divide)
    include_lm_head: bool = True

    def validate(self) -> QuantSpec:
        if self.method not in QUANT_METHODS:
            raise ConfigError(f"quantization method must be one of {QUANT_METHODS}, got {self.method!r}")
        if self.method == "int4" and self.group_size not in INT4_GROUP_SIZES:
            raise ConfigError(f"int4 group_size must be one of {INT4_GROUP_SIZES}, got {self.group_size}")
        if self.method == "int8" and self.group_size != 0:
            raise ConfigError("int8 quantization is per output row (group_size 0)")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "group_size": self.group_size, "include_lm_head": self.include_lm_head}

    @classmethod
    def from_dict(cls, data: Any) -> QuantSpec:
        if not isinstance(data, dict):
            raise CheckpointError(f"invalid quantization record {data!r}")
        try:
            return cls(method=str(data["method"]), group_size=int(data.get("group_size", 0)),
                       include_lm_head=bool(data.get("include_lm_head", True))).validate()
        except (KeyError, TypeError, ValueError, ConfigError) as exc:
            raise CheckpointError(f"invalid quantization record {data!r}: {exc}") from exc

    @property
    def label(self) -> str:
        return self.method if self.method == "int8" else f"int4 (groups of {self.group_size})"


# ---------------------------------------------------------------------------------- tensors
def _row_blocks(rows: int) -> Iterator[slice]:
    for start in range(0, rows, _ROW_BLOCK):
        yield slice(start, min(rows, start + _ROW_BLOCK))


def quantize_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row int8: returns ``(qweight int8 [out, in], scales bf16 [out])``."""
    if weight.dim() != 2:
        raise ConfigError("only 2-D weights can be quantized")
    rows, cols = weight.shape
    q = torch.empty(rows, cols, dtype=torch.int8)
    scales = torch.empty(rows, dtype=torch.bfloat16)
    for block in _row_blocks(rows):
        w = weight[block].float()
        s = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-12).to(torch.bfloat16)  # the stored (rounded) scale
        q[block] = torch.clamp(torch.round(w / s.float()[:, None]), -127, 127).to(torch.int8)
        scales[block] = s
    return q, scales


def dequantize_int8(qweight: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    # int8 codes are exact in bf16/fp16/fp32, and the product is rounded once, so computing in
    # the target dtype gives the same values as computing in float32 with less memory traffic.
    return qweight.to(dtype) * scales.to(dtype)[:, None]


def int4_group_size_for(in_features: int, preferred: int) -> int:
    """The largest supported group size not above ``preferred`` that divides ``in_features``."""
    for size in sorted((g for g in INT4_GROUP_SIZES if g <= preferred), reverse=True):
        if in_features % size == 0:
            return size
    raise ConfigError(f"no int4 group size <= {preferred} divides {in_features} input features")


def quantize_int4(weight: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric groupwise int4: returns ``(qweight uint8 [out, in/2], qparams bf16 [in/g, out, 2])``."""
    if weight.dim() != 2:
        raise ConfigError("only 2-D weights can be quantized")
    rows, cols = weight.shape
    if cols % group_size or cols % 2:
        raise ConfigError(f"{cols} input features are not a multiple of the int4 group size {group_size}")
    groups = cols // group_size
    packed = torch.empty(rows, cols // 2, dtype=torch.uint8)
    qparams = torch.empty(groups, rows, 2, dtype=torch.bfloat16)
    for block in _row_blocks(rows):
        w = weight[block].float().reshape(-1, groups, group_size)
        low, high = w.amin(dim=-1, keepdim=True), w.amax(dim=-1, keepdim=True)
        mid, half = (high + low) / 2.0, (high - low) / 2.0
        # Round-to-nearest over the full range wastes levels on rare outliers; narrowing the
        # range a little often lowers the group's squared error.  Try a few ranges and keep
        # the best one per group (ratio 1.0 is plain min/max quantization).
        best_err, best_scale, best_zero, best_codes = _int4_attempt(w, mid, half, _INT4_CLIP_RATIOS[0])
        for ratio in _INT4_CLIP_RATIOS[1:]:
            err, scale, zero, codes = _int4_attempt(w, mid, half, ratio)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, scale, best_scale)
            best_zero = torch.where(better, zero, best_zero)
            best_codes = torch.where(better, codes, best_codes)
        codes8 = best_codes.to(torch.uint8).reshape(-1, cols)
        packed[block] = codes8[:, 0::2] | (codes8[:, 1::2] << 4)
        qparams[:, block, 0] = best_scale.reshape(-1, groups).T.to(torch.bfloat16)
        qparams[:, block, 1] = best_zero.reshape(-1, groups).T.to(torch.bfloat16)
    return packed, qparams


def _int4_attempt(w: torch.Tensor, mid: torch.Tensor, half: torch.Tensor,
                  ratio: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Squared error, scale, zero point and codes of each group for one clipping ``ratio``."""
    scale = (2.0 * half * ratio / 15.0).clamp(min=1e-12).to(torch.bfloat16).float()
    zero = (mid - half * ratio + 8.0 * scale).to(torch.bfloat16).float()  # stored values; codes fit them
    codes = torch.clamp(torch.round((w - zero) / scale + 8.0), 0, 15)
    err = ((codes - 8.0) * scale + zero - w).square().sum(dim=-1, keepdim=True)
    return err, scale, zero, codes


def _int4_codes_u8(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``[rows, in/2]`` bytes into uint8 codes ``[rows, in]`` (low nibble = even column)."""
    rows, half = packed.shape
    out = torch.empty(rows, half, 2, dtype=torch.uint8)
    torch.bitwise_and(packed, 0x0F, out=out[:, :, 0])
    torch.bitwise_right_shift(packed, 4, out=out[:, :, 1])
    return out.view(rows, half * 2)


def _int4_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``[rows, in/2]`` bytes into int32 codes ``[rows, in]`` (low nibble = even column)."""
    return _int4_codes_u8(packed).to(torch.int32)


def dequantize_int4(qweight: torch.Tensor, qparams: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    rows, cols = qweight.shape[0], qweight.shape[1] * 2
    groups = qparams.shape[0]
    group = cols // groups
    codes = _int4_codes(qweight).float().reshape(rows, groups, group)
    scale = qparams[:, :, 0].float().T.reshape(rows, groups, 1)
    zero = qparams[:, :, 1].float().T.reshape(rows, groups, 1)
    return ((codes - 8.0) * scale + zero).reshape(rows, cols).to(dtype)


# ---------------------------------------------------------------------------------- int4 kernel layout
# PyTorch's int4 CPU kernel reads its own packed copy of a weight (``_convert_weight_to_int4pack_for_cpu``):
# output rows in blocks whose bytes run input column by input column, two rows' codes to a byte
# (low nibble first).  The block size and which two rows share a byte depend on the CPU's vector
# width and are not documented: blocks of 64 rows pairing row i with i + 32 under AVX-512, blocks
# of 32 pairing i with i + 16 under AVX2, adjacent rows without them.  A layer uses a layout from
# this list only after it reproduced every one of the layer's codes from the packed copy.
_INT4_LAYOUTS: tuple[tuple[int, str], ...] = (
    (64, "half"), (32, "half"), (16, "half"), (64, "adjacent"), (32, "adjacent"), (16, "adjacent"))
_int4_layout_seen: list[tuple[int, str]] = []  # the layout the last layer matched, tried first


def _unpack_int4_kernel_rows(packed: torch.Tensor, layout: tuple[int, str], out: torch.Tensor) -> None:
    """Write the codes of whole row blocks of the kernel's packed layout (``[rows, in/2]``) into ``out``.

    ``out`` is ``[rows, in]`` (uint8); ``rows`` is a multiple of the layout's block."""
    block, pairing = layout
    rows, cols = out.shape
    blocks = rows // block
    source = packed.reshape(blocks, cols, block // 2)  # each block's bytes, input column by input column
    target = out.view(blocks, block, cols)
    if pairing == "half":  # row i and row i + block/2 share a byte
        low, high = target[:, : block // 2], target[:, block // 2:]
    else:  # row 2j and row 2j + 1 share a byte
        pairs = target.view(blocks, block // 2, 2, cols)
        low, high = pairs[:, :, 0], pairs[:, :, 1]
    torch.bitwise_and(source, 0x0F, out=low.transpose(1, 2))
    torch.bitwise_right_shift(source, 4, out=high.transpose(1, 2))


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape:
        return False
    if a.numel() % 8 == 0 and a.is_contiguous() and b.is_contiguous():  # 8 bytes at a time: several times faster
        return torch.equal(a.reshape(-1).view(torch.int64), b.reshape(-1).view(torch.int64))
    return torch.equal(a, b)


def _int4_kernel_layout(packed: torch.Tensor, codes: torch.Tensor,
                        candidates: tuple[tuple[int, str], ...]) -> tuple[int, str] | None:
    """The first layout of ``candidates`` that reproduces ``codes`` (uint8 ``[rows, in]``) exactly from ``packed``."""
    rows, cols = codes.shape
    if packed.dtype != torch.uint8 or tuple(packed.shape) != (rows, cols // 2) or not packed.is_contiguous():
        return None
    decoded = torch.empty(rows, cols, dtype=torch.uint8)
    for layout in candidates:
        if rows % layout[0] == 0:
            _unpack_int4_kernel_rows(packed, layout, decoded)
            if _same_bytes(decoded, codes):
                return layout
    return None


# ---------------------------------------------------------------------------------- block products
_SCRATCH = SCRATCH  # the per-thread buffers, shared with the dense layers' block products


def _block_rows(out_features: int, in_features: int) -> int:
    """Output rows dequantized per block: about ``_BLOCK_WEIGHTS`` weights, a multiple of 64 rows."""
    return min(out_features, max(64, _BLOCK_WEIGHTS // in_features // 64 * 64))


# ---------------------------------------------------------------------------------- module
class QuantizedLinear(nn.Module):
    """A linear layer whose weight is stored as int8 or int4 (see the module docstring)."""

    qweight: torch.Tensor  # registered buffers (declared for type checkers)
    scales: torch.Tensor
    qparams: torch.Tensor

    def __init__(self, in_features: int, out_features: int, *, bias: bool, method: str, group_size: int = 0,
                 dtype: torch.dtype = torch.bfloat16, device: torch.device | str | None = None) -> None:
        super().__init__()
        if method not in QUANT_METHODS:
            raise ConfigError(f"unknown quantization method {method!r}")
        self.in_features, self.out_features = in_features, out_features
        self.method = method
        self.compute_dtype = dtype
        if method == "int8":
            self.group_size = 0
            self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.int8, device=device))
            self.register_buffer("scales", torch.empty(out_features, dtype=torch.bfloat16, device=device))
        else:
            if in_features % group_size or in_features % 2:
                raise ConfigError(f"int4 group size {group_size} does not divide {in_features} input features")
            self.group_size = group_size
            self.register_buffer("qweight", torch.empty(out_features, in_features // 2, dtype=torch.uint8, device=device))
            self.register_buffer("qparams", torch.empty(in_features // group_size, out_features, 2,
                                                        dtype=torch.bfloat16, device=device))
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.empty(out_features, dtype=dtype, device=device), requires_grad=False) if bias else None)
        self._kernel_weight: torch.Tensor | None = None  # int4: CPU-specific packed layout (never saved)
        self._kernel_layout: tuple[int, str] | None = None  # set when block products can read the packed copy

    @property
    def weight(self) -> torch.Tensor:  # pragma: no cover - guard against code that expects nn.Linear
        raise AttributeError("a quantized linear layer has no floating-point .weight; use dequantized_weight()")

    def dequantized_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.method == "int8":
            return dequantize_int8(self.qweight, self.scales, dtype)
        if self._kernel_layout is not None:  # the same values, from the packed copy the layer reads
            out = torch.empty(self.out_features, self.in_features, dtype=dtype)
            self._dequantize_rows(0, self.out_features, out)
            return out
        return dequantize_int4(self.qweight, self.qparams, dtype)

    @property
    def uses_int4_kernel(self) -> bool:
        """PyTorch's int4 CPU kernel needs a multiple of 16 output rows; other layers dequantize."""
        return self.method == "int4" and self.out_features % 16 == 0

    @property
    def reads_packed_copy(self) -> bool:
        """Whether this int4 layer's block products read the kernel's packed copy, not the stored one."""
        return self._kernel_layout is not None

    def prepare(self, *, release_stored: bool = False) -> int:
        """Build the int4 kernel layout (row block by row block) from the stored portable one.

        Each row block is decoded again from its packed copy.  When a known layout reproduces
        every code of the layer, block products read the packed copy from then on, and with
        ``release_stored`` the memory of the stored copy's file pages is given back: they are read
        from the file again only if the stored copy is, as when the state dict is.  Pass it only
        for weights just loaded from a file, which nothing has written.  Returns the bytes given back."""
        if not self.uses_int4_kernel or self._kernel_weight is not None:
            return 0
        if self.qweight.device.type != "cpu":
            raise CheckpointError("int4 quantized layers run on the CPU only")
        parts: list[torch.Tensor] = []
        layout: tuple[int, str] | None = None
        for index, block in enumerate(_row_blocks(self.out_features)):
            codes = _int4_codes_u8(self.qweight[block])
            parts.append(torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes.to(torch.int32), 2))
            if index == 0:  # the layout the last layer had is tried first
                layout = _int4_kernel_layout(parts[-1], codes, tuple(dict.fromkeys(_int4_layout_seen + list(_INT4_LAYOUTS))))
            elif layout is not None:
                layout = _int4_kernel_layout(parts[-1], codes, (layout,))
            del codes
        self._kernel_weight = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        del parts
        self._kernel_layout = layout
        if layout is None:
            return 0
        _int4_layout_seen[:] = [layout]
        return release_file_pages(self.qweight) if release_stored else 0

    def _int8_kernel_fits(self, tokens: int) -> bool:
        """Whether the int8 kernel can read this weight safely for a call of ``tokens`` rows.

        Each row must keep the alignment of the first (``in_features`` a multiple of 16), and for
        more than ``_INT8_ANY_ALIGNMENT_ROWS`` rows the weight must start on a 16-byte boundary."""
        return (self.in_features % 16 == 0
                and (tokens <= _INT8_ANY_ALIGNMENT_ROWS or self.qweight.data_ptr() % 16 == 0))

    def _dequantize_rows(self, start: int, end: int, out: torch.Tensor) -> None:
        """Write rows ``start:end`` of the dequantized weight into ``out`` (``[end - start, in]``).

        The values are those of :func:`dequantize_int8` / :func:`dequantize_int4` in ``out``'s
        dtype: int8 codes are exact in bf16 and their product with the scale is rounded once to
        that dtype; int4 is computed in float32 and rounded once, as the reference does."""
        if self.method == "int8":
            out.copy_(self.qweight[start:end])
            out.mul_(self.scales[start:end, None].to(out.dtype))
            return
        group, half = self.group_size, self.in_features // 2
        layout = self._kernel_layout
        if layout is not None and (start % layout[0] or end % layout[0]):
            layout = None  # not whole blocks of the packed copy: read the stored one
        unit = layout[0] if layout is not None else 1  # steps cover whole blocks of the packed copy
        step = max(unit, _INT4_STEP_WEIGHTS // self.in_features // unit * unit)
        codes = _SCRATCH.get("int4-codes", step * self.in_features, torch.uint8)
        values = _SCRATCH.get("int4-values", step * self.in_features, torch.float32)
        for first in range(start, end, step):
            last = min(end, first + step)
            rows = last - first
            flat = codes[: rows * self.in_features]
            if layout is not None:
                assert self._kernel_weight is not None
                _unpack_int4_kernel_rows(self._kernel_weight[first:last], layout, flat.view(rows, self.in_features))
            else:
                pairs = flat.view(rows, half, 2)
                packed = self.qweight[first:last]
                torch.bitwise_and(packed, 0x0F, out=pairs[:, :, 0])
                torch.bitwise_right_shift(packed, 4, out=pairs[:, :, 1])
            work = values[: rows * self.in_features].view(rows, self.in_features // group, group)
            work.copy_(flat.view(rows, self.in_features // group, group))
            params = self.qparams[:, first:last].float()  # [groups, rows, 2]
            work.sub_(8.0).mul_(params[:, :, 0].t().contiguous().unsqueeze(-1))
            work.add_(params[:, :, 1].t().contiguous().unsqueeze(-1))
            out[first - start:last - start].copy_(work.view(rows, self.in_features))

    def _block_product(self, x2: torch.Tensor) -> torch.Tensor:
        """``x2 @ W.T`` for many rows of ``x2``, dequantizing ``W`` one block of output rows at a time."""
        rows = _block_rows(self.out_features, self.in_features)
        work = work_dtype(self.compute_dtype)  # float32 where bf16 products are slow
        block = _SCRATCH.get("block", rows * self.in_features, work).view(rows, self.in_features)
        x_t = x2.to(work).t()
        y_t = torch.empty(self.out_features, x2.shape[0], dtype=work)
        for start in range(0, self.out_features, rows):
            end = min(self.out_features, start + rows)
            weight = block[: end - start]
            self._dequantize_rows(start, end, weight)
            torch.mm(weight, x_t, out=y_t[start:end])
        return y_t.t().contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, self.in_features)
        tokens = x2.shape[0]
        if x2.requires_grad and torch.is_grad_enabled():
            y = F.linear(x2.to(self.compute_dtype), self.dequantized_weight(self.compute_dtype))
        elif self.method == "int8" and tokens <= _INT8_KERNEL_ROWS and self._int8_kernel_fits(tokens):
            xb = x2.to(torch.bfloat16).contiguous()
            if xb.data_ptr() % 32:
                xb = xb.clone()  # a new tensor starts on a 64-byte boundary
            y = torch.ops.aten._weight_int8pack_mm(xb, self.qweight, self.scales)
        elif self.method == "int4" and self.uses_int4_kernel and tokens <= _INT4_KERNEL_ROWS:
            if self._kernel_weight is None:
                self.prepare()
            assert self._kernel_weight is not None
            y = torch.ops.aten._weight_int4pack_mm_for_cpu(x2.to(torch.bfloat16).contiguous(), self._kernel_weight,
                                                            self.group_size, self.qparams)
        else:
            y = self._block_product(x2)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.to(x.dtype).reshape(*shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        detail = f"groups of {self.group_size}" if self.method == "int4" else "per row"
        return f"in_features={self.in_features}, out_features={self.out_features}, {self.method} {detail}, bias={self.bias is not None}"


# ---------------------------------------------------------------------------------- model surgery
def _is_target(name: str, module: nn.Module, spec: QuantSpec) -> bool:
    if not isinstance(module, nn.Linear):
        return False
    if name.startswith("model.layers."):
        return True
    return spec.include_lm_head and name == "lm_head.proj"


def quantized_module_names(model: nn.Module, spec: QuantSpec) -> list[str]:
    """The linear layers :func:`apply_quantization` replaces: every block's projections and an untied output head."""
    return [name for name, module in model.named_modules() if _is_target(name, module, spec)]


def apply_quantization(model: nn.Module, spec: QuantSpec) -> list[str]:
    """Replace the target ``nn.Linear`` modules with empty :class:`QuantizedLinear` ones (any device, meta included)."""
    spec.validate()
    names = quantized_module_names(model, spec)
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        linear = getattr(parent, child)
        assert isinstance(linear, nn.Linear)
        group = int4_group_size_for(linear.in_features, spec.group_size) if spec.method == "int4" else 0
        dtype = linear.weight.dtype if linear.weight.is_floating_point() else torch.bfloat16
        replacement = QuantizedLinear(linear.in_features, linear.out_features, bias=linear.bias is not None,
                                      method=spec.method, group_size=group, dtype=dtype, device=linear.weight.device)
        setattr(parent, child, replacement)
    return names


def quantize_weight(weight: torch.Tensor, spec: QuantSpec) -> dict[str, torch.Tensor]:
    """The stored entries (suffix -> tensor) for one linear weight ``[out, in]``."""
    if spec.method == "int8":
        qweight, scales = quantize_int8(weight)
        return {"qweight": qweight, "scales": scales}
    qweight, qparams = quantize_int4(weight, int4_group_size_for(weight.shape[1], spec.group_size))
    return {"qparams": qparams, "qweight": qweight}


def quantized_entry_shapes(out_features: int, in_features: int, spec: QuantSpec) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Safetensors dtype and shape of each stored entry of one ``[out, in]`` weight (no data needed)."""
    if spec.method == "int8":
        return {"qweight": ("I8", (out_features, in_features)), "scales": ("BF16", (out_features,))}
    group = int4_group_size_for(in_features, spec.group_size)
    return {"qparams": ("BF16", (in_features // group, out_features, 2)), "qweight": ("U8", (out_features, in_features // 2))}


def quantize_state_dict(state: dict[str, torch.Tensor], module_names: list[str], spec: QuantSpec) -> dict[str, torch.Tensor]:
    """Replace ``<name>.weight`` of every module in ``module_names`` by its quantized entries."""
    out = dict(state)
    for name in module_names:
        weight = out.pop(f"{name}.weight")
        for suffix, tensor in quantize_weight(weight, spec).items():
            out[f"{name}.{suffix}"] = tensor
    return out


@dataclass(frozen=True)
class PreparedInt4:
    """What :func:`prepare_quantized` did to a model's int4 layers."""

    packed_layers: int  # layers given a packed copy for the int4 kernel
    single_copy_layers: int  # of those, the layers whose block products read the packed copy
    released_bytes: int  # memory of stored copies given back


def prepare_quantized(model: nn.Module, *, release_stored: bool = False) -> PreparedInt4:
    """Build the CPU kernel layouts of every int4 layer (call after loading the weights).

    ``release_stored``: give back the memory of the stored copies that are no longer read (see
    :meth:`QuantizedLinear.prepare`); only for weights just loaded from a file."""
    packed = single = released = 0
    for module in model.modules():
        if isinstance(module, QuantizedLinear) and module.uses_int4_kernel:
            already = module._kernel_weight is not None
            released += module.prepare(release_stored=release_stored)
            packed += 1
            single += module.reads_packed_copy
            if already and release_stored and module.reads_packed_copy:
                released += release_file_pages(module.qweight)
    return PreparedInt4(packed, single, released)
