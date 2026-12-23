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
never written to disk.  A checkpoint therefore loads correctly on any machine.

Kernels: ``torch.ops.aten._weight_int8pack_mm`` and ``_weight_int4pack_mm_for_cpu`` serve
generation (one token at a time, where reading the weights dominates).  For int8 with many
tokens at once (reading a prompt) the int8 kernel is slow, so the weight is dequantized to
bf16 for that call instead.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from foundation_model.core.errors import CheckpointError, ConfigError

__all__ = [
    "QUANT_METHODS",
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
_SMALL_BATCH = 4  # at most this many rows (tokens) go through the int8 kernel; more are dequantized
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


def _int4_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``[rows, in/2]`` bytes into int32 codes ``[rows, in]`` (low nibble = even column)."""
    out = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.int32)
    out[:, 0::2] = (packed & 0x0F).to(torch.int32)
    out[:, 1::2] = (packed >> 4).to(torch.int32)
    return out


def dequantize_int4(qweight: torch.Tensor, qparams: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    rows, cols = qweight.shape[0], qweight.shape[1] * 2
    groups = qparams.shape[0]
    group = cols // groups
    codes = _int4_codes(qweight).float().reshape(rows, groups, group)
    scale = qparams[:, :, 0].float().T.reshape(rows, groups, 1)
    zero = qparams[:, :, 1].float().T.reshape(rows, groups, 1)
    return ((codes - 8.0) * scale + zero).reshape(rows, cols).to(dtype)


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

    @property
    def weight(self) -> torch.Tensor:  # pragma: no cover - guard against code that expects nn.Linear
        raise AttributeError("a quantized linear layer has no floating-point .weight; use dequantized_weight()")

    def dequantized_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.method == "int8":
            return dequantize_int8(self.qweight, self.scales, dtype)
        return dequantize_int4(self.qweight, self.qparams, dtype)

    @property
    def uses_int4_kernel(self) -> bool:
        """PyTorch's int4 CPU kernel needs a multiple of 16 output rows; other layers dequantize."""
        return self.method == "int4" and self.out_features % 16 == 0

    def prepare(self) -> None:
        """Build the int4 kernel layout (row block by row block) from the stored portable one."""
        if not self.uses_int4_kernel or self._kernel_weight is not None:
            return
        if self.qweight.device.type != "cpu":
            raise CheckpointError("int4 quantized layers run on the CPU only")
        parts = [torch.ops.aten._convert_weight_to_int4pack_for_cpu(_int4_codes(self.qweight[block]), 2)
                 for block in _row_blocks(self.out_features)]
        self._kernel_weight = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, self.in_features)
        if self.method == "int8":
            if x2.shape[0] <= _SMALL_BATCH:
                y = torch.ops.aten._weight_int8pack_mm(x2.to(torch.bfloat16).contiguous(), self.qweight, self.scales)
            else:
                y = F.linear(x2.to(self.compute_dtype), dequantize_int8(self.qweight, self.scales, self.compute_dtype))
        elif self.uses_int4_kernel:
            if self._kernel_weight is None:
                self.prepare()
            assert self._kernel_weight is not None
            y = torch.ops.aten._weight_int4pack_mm_for_cpu(x2.to(torch.bfloat16).contiguous(), self._kernel_weight,
                                                            self.group_size, self.qparams)
        else:
            y = F.linear(x2.to(self.compute_dtype), dequantize_int4(self.qweight, self.qparams, self.compute_dtype))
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


def prepare_quantized(model: nn.Module) -> None:
    """Build the CPU kernel layouts of every int4 layer (call after loading the weights)."""
    for module in model.modules():
        if isinstance(module, QuantizedLinear):
            module.prepare()
