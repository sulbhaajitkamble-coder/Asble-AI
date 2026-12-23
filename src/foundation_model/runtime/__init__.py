"""Inference runtime: checkpoint loading, the runtime facade, batching and optimization.

Everything that needs torch loads lazily, so ``import foundation_model.runtime`` is cheap.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "InferenceRuntime": "foundation_model.runtime.inference",
    "InferenceBackend": "foundation_model.runtime.inference",
    "LocalTorchBackend": "foundation_model.runtime.inference",
    "RuntimeStatus": "foundation_model.runtime.inference",
    "ChatResult": "foundation_model.runtime.inference",
    "BatchScheduler": "foundation_model.runtime.batching",
    "load_checkpoint": "foundation_model.runtime.model_loader",
    "save_checkpoint": "foundation_model.runtime.model_loader",
    "read_checkpoint_metadata": "foundation_model.runtime.model_loader",
    "ensure_local_path": "foundation_model.runtime.model_loader",
    "LoadedCheckpoint": "foundation_model.runtime.model_loader",
    "maybe_compile": "foundation_model.runtime.optimization",
    "memory_report": "foundation_model.runtime.optimization",
    "profile_forward": "foundation_model.runtime.optimization",
    "measure_decode_throughput": "foundation_model.runtime.optimization",
}

__all__ = list(_LAZY)


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
