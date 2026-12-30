"""Matrix products for bf16 models on CPUs without native bf16 math.

PyTorch computes a bf16 matrix product with oneDNN. That is fast on a CPU with AMX or
AVX-512 BF16 instructions. On an x86 CPU with neither (AVX2 or AVX-512 alone, as in many
servers), oneDNN emulates the bf16 instructions. A product over many rows, such as a prompt
being read or a training batch, then runs 2 to 4 times slower than the same product in
float32. Converting the whole weight to float32 would double its memory. So a long product
converts one block of weight rows at a time into a per-thread buffer and multiplies it in
float32:

* :func:`linear` is ``F.linear`` with that choice. It uses the block product when the weight
  and the input are bf16, the CPU has no native bf16 math and at least :data:`MIN_TOKENS`
  rows are multiplied. Otherwise it uses ``F.linear``: for short products, where the bf16 path
  is as fast, and for every product on a CPU with native bf16 math.
* :class:`Linear` is an ``nn.Linear`` that computes with :func:`linear`. The model's layers
  use it, so its parameters and state dict are those of ``nn.Linear``.

The result is the product rounded once to bf16, which is what the bf16 path computes, up to
the order of the sums. When the weight is frozen, as in LoRA training, the gradient to the
input is computed the same way, by blocks in float32. A weight that needs a gradient uses
``F.linear``.

The ``FM_BF16_MATH`` environment variable overrides the choice. ``native`` always uses
``F.linear``. ``fp32`` uses the blocks on any CPU, for tests and measurements. ``auto``, or
leaving it unset, asks the CPU.
"""

from __future__ import annotations

import functools
import os
import platform
import threading

import torch
import torch.nn.functional as F
from torch import nn

MIN_TOKENS = 32  # rows of input from which the block product is used (measured: it gains from about 24)
BLOCK_WEIGHTS = 1 << 22  # weight values converted per block (16 MB in float32)
BLOCK_RESULTS = 1 << 22  # float32 results per block: long inputs get blocks of fewer rows
CHUNK_VALUES = 1 << 24  # float32 values of one chunk of input rows (64 MB): longer inputs go in chunks

_CHOICES = ("auto", "native", "fp32")


class Scratch(threading.local):
    """Buffers that a thread reuses from call to call, so long products allocate no weight-sized memory."""

    def __init__(self) -> None:
        self.buffers: dict[str, torch.Tensor] = {}

    def get(self, key: str, numel: int, dtype: torch.dtype) -> torch.Tensor:
        buffer = self.buffers.get(key)
        if buffer is None or buffer.numel() < numel or buffer.dtype != dtype:
            # A tensor made in inference mode cannot be changed outside it. A normal one can be
            # changed in both, so the buffer serves calls in and out of inference mode.
            with torch.inference_mode(False):
                buffer = torch.empty(numel, dtype=dtype)
            self.buffers[key] = buffer
        return buffer[:numel]


SCRATCH = Scratch()


@functools.lru_cache(maxsize=1)
def _cpu_bf16() -> tuple[bool, str]:
    if platform.machine().lower() not in ("x86_64", "amd64", "i386", "i686", "x86"):
        return True, "not an x86 CPU"
    probes = [getattr(torch.cpu, name, None) for name in ("_is_amx_tile_supported", "_is_avx512_bf16_supported")]
    if any(probe is None for probe in probes):
        return True, "this PyTorch cannot tell"
    try:
        if probes[0]():  # type: ignore[misc]
            return True, "this CPU has AMX"
        if probes[1]():  # type: ignore[misc]
            return True, "this CPU has AVX-512 BF16"
    except RuntimeError:
        return True, "this PyTorch cannot tell"
    return False, "this CPU has neither AMX nor AVX-512 BF16"


def cpu_has_native_bf16() -> bool:
    """Whether PyTorch's own bf16 path is kept for this CPU: it has AMX or AVX-512 BF16, it is
    not an x86 CPU, or this PyTorch cannot tell."""
    return _cpu_bf16()[0]


@functools.lru_cache(maxsize=8)
def _native(choice: str) -> bool:
    if choice not in _CHOICES:
        raise ValueError(f"FM_BF16_MATH must be one of {', '.join(_CHOICES)}, not {choice!r}")
    if choice == "auto":
        return cpu_has_native_bf16()
    return choice == "native"


def native_bf16_math() -> bool:
    """Whether bf16 products use PyTorch's own bf16 path (``FM_BF16_MATH``, else the CPU decides)."""
    return _native(os.environ.get("FM_BF16_MATH", "auto").strip().lower() or "auto")


def describe_bf16_math() -> str:
    """How bf16 products are computed here, and why, in one line (for ``asble doctor``)."""
    choice = os.environ.get("FM_BF16_MATH", "auto").strip().lower() or "auto"
    how = ("PyTorch's own bf16 products" if _native(choice)
           else f"float32 blocks for products of {MIN_TOKENS} or more tokens")
    return f"{how} ({_cpu_bf16()[1] if choice == 'auto' else 'FM_BF16_MATH=' + choice})"


def math_environment() -> dict[str, object]:
    """How this process computes, for a report to keep next to its results: the same model and data
    give slightly different numbers with native bf16 products than with float32 blocks, and a
    machine can move to another CPU between two measurements.  ``bf16_math`` is ``native`` or
    ``fp32``, and ``bf16_math_reason`` says why (the CPU, or ``FM_BF16_MATH``).  It also keeps
    ``peak_memory_bytes``, the most memory the process has held so far, so that a report built at
    the end of a run says how much memory its results took (None where the system does not say)."""
    from foundation_model.core.device import cpu_model, peak_memory_bytes

    choice = os.environ.get("FM_BF16_MATH", "auto").strip().lower() or "auto"
    native = native_bf16_math()
    return {"torch": torch.__version__, "python": platform.python_version(), "threads": torch.get_num_threads(),
            "cpu": cpu_model(), "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "bf16_math": "native" if native else "fp32",
            "bf16_math_reason": _cpu_bf16()[1] if choice == "auto" else f"FM_BF16_MATH={choice}",
            "peak_memory_bytes": peak_memory_bytes()}


def work_dtype(dtype: torch.dtype) -> torch.dtype:
    """The dtype that long products of ``dtype`` values are computed in: float32 for bf16 on a CPU
    without native bf16 math, else ``dtype`` itself."""
    return torch.float32 if dtype == torch.bfloat16 and not native_bf16_math() else dtype


def _block_rows(out_features: int, in_features: int, tokens: int) -> int:
    """Weight rows per block: about :data:`BLOCK_WEIGHTS` weights and :data:`BLOCK_RESULTS` results, a multiple of 64."""
    rows = min(BLOCK_WEIGHTS // in_features, BLOCK_RESULTS // max(1, tokens))
    return min(out_features, max(64, rows // 64 * 64))


def _chunk_rows(in_features: int) -> int:
    return max(MIN_TOKENS, CHUNK_VALUES // in_features)


def _forward_blocks(x2: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """``x2 @ weight.T + bias`` (``x2`` is ``[tokens, in]``) in float32 blocks, rounded once to ``x2``'s dtype."""
    tokens, in_features = x2.shape
    out_features = weight.shape[0]
    y = torch.empty(tokens, out_features, dtype=x2.dtype)
    step = _chunk_rows(in_features)
    for first in range(0, tokens, step):
        last = min(tokens, first + step)
        count = last - first
        x32 = SCRATCH.get("dense-input", count * in_features, torch.float32).view(count, in_features)
        x32.copy_(x2[first:last])
        rows = _block_rows(out_features, in_features, count)
        block = SCRATCH.get("dense-weight", rows * in_features, torch.float32)
        result = SCRATCH.get("dense-result", count * rows, torch.float32)
        for start in range(0, out_features, rows):
            end = min(out_features, start + rows)
            w = block[: (end - start) * in_features].view(end - start, in_features)
            w.copy_(weight[start:end])
            part = result[: count * (end - start)].view(count, end - start)
            if bias is None:
                torch.mm(x32, w.t(), out=part)
            else:
                torch.addmm(bias[start:end].to(torch.float32), x32, w.t(), out=part)
            y[first:last, start:end].copy_(part)
    return y


def _input_grad_blocks(grad_y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``grad_y @ weight`` (``grad_y`` is ``[tokens, out]``) in float32 blocks, rounded once to ``grad_y``'s dtype."""
    tokens, out_features = grad_y.shape
    in_features = weight.shape[1]
    grad_x = torch.empty(tokens, in_features, dtype=grad_y.dtype)
    step = _chunk_rows(in_features)
    for first in range(0, tokens, step):
        last = min(tokens, first + step)
        count = last - first
        total = SCRATCH.get("dense-grad", count * in_features, torch.float32).view(count, in_features)
        total.zero_()
        rows = _block_rows(out_features, in_features, count)
        block = SCRATCH.get("dense-weight", rows * in_features, torch.float32)
        part_buffer = SCRATCH.get("dense-result", count * rows, torch.float32)
        for start in range(0, out_features, rows):
            end = min(out_features, start + rows)
            w = block[: (end - start) * in_features].view(end - start, in_features)
            w.copy_(weight[start:end])
            part = part_buffer[: count * (end - start)].view(count, end - start)
            part.copy_(grad_y[first:last, start:end])
            total.addmm_(part, w)
        grad_x[first:last].copy_(total)
    return grad_x


class _FrozenWeightProduct(torch.autograd.Function):
    """The block product with a gradient to the input only (the weight and bias are frozen)."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x2: torch.Tensor, weight: torch.Tensor,
                bias: torch.Tensor | None) -> torch.Tensor:
        ctx.save_for_backward(weight)
        return _forward_blocks(x2, weight, bias)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (weight,) = ctx.saved_tensors  # type: ignore[attr-defined]
        return _input_grad_blocks(grads[0].contiguous(), weight), None, None


def uses_blocks(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether :func:`linear` computes ``x`` with ``weight`` by float32 blocks."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.device.type != "cpu" or x.dim() == 0:
        return False
    if x.numel() // max(1, x.shape[-1]) < MIN_TOKENS:
        return False
    return not native_bf16_math()


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """``F.linear(x, weight, bias)``, computed by float32 blocks where that is faster (see the module notes)."""
    if not uses_blocks(x, weight):
        return F.linear(x, weight, bias)
    grad = torch.is_grad_enabled()
    if grad and (weight.requires_grad or (bias is not None and bias.requires_grad)):
        return F.linear(x, weight, bias)  # the weight's own gradient is left to PyTorch
    x2 = x.reshape(-1, x.shape[-1])
    if grad and x2.requires_grad:
        y = _FrozenWeightProduct.apply(x2, weight, bias)
    else:
        y = _forward_blocks(x2, weight, bias)
    return y.reshape(*x.shape[:-1], weight.shape[0])


class Linear(nn.Linear):
    """``nn.Linear`` computed with :func:`linear`: the same parameters, state dict and results."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)
