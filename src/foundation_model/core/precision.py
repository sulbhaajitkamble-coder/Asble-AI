"""Data-type parsing, capability checks and autocast helpers."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import torch

_ALIASES = {
    "float32": "float32",
    "fp32": "float32",
    "float": "float32",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
    "half": "float16",
}


def canonical_dtype_name(name: str) -> str:
    """Normalise aliases: ``bf16`` -> ``bfloat16``."""
    try:
        return _ALIASES[name.strip().lower()]
    except KeyError:
        raise ValueError(f"Unsupported dtype {name!r}; use one of {sorted(set(_ALIASES))}") from None


def resolve_dtype(name: str | torch.dtype) -> torch.dtype:
    """Convert a dtype name (or dtype) into a ``torch.dtype``."""
    import torch

    if isinstance(name, torch.dtype):
        return name
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[canonical_dtype_name(name)]


def dtype_name(dtype: torch.dtype) -> str:
    import torch

    return {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}.get(dtype, str(dtype))


def is_dtype_supported(dtype: torch.dtype, device: torch.device) -> bool:
    """Best-effort check that ``dtype`` is usable for inference on ``device``."""
    import torch

    if dtype == torch.float32:
        return True
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        return bool(torch.cuda.is_bf16_supported()) if dtype == torch.bfloat16 else True
    if device.type in ("cpu", "mps"):
        try:
            a = torch.ones(2, 2, dtype=dtype, device=device)
            _ = a @ a
            return True
        except (RuntimeError, TypeError):
            return False
    return False


@contextlib.contextmanager
def autocast_context(device: torch.device, dtype: torch.dtype, enabled: bool = True) -> Iterator[None]:
    """Autocast for reduced-precision compute; a no-op for float32 or when disabled."""
    import torch

    if not enabled or dtype == torch.float32:
        yield
        return
    with torch.autocast(device_type=device.type, dtype=dtype):
        yield
