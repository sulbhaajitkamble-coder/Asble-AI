"""Autoregressive text generation.

Torch-free pieces (configuration, stop handling, streaming text assembly) import eagerly;
the engine and the logits processors (which need torch) load on first access.
"""

from __future__ import annotations

import importlib
from typing import Any

from foundation_model.generation.config import GenerationConfig
from foundation_model.generation.stopping import FinishReason, find_stop, stop_prefix_overlap
from foundation_model.generation.streaming import StreamChunk, TextAccumulator

_LAZY = {
    "GenerationEngine": "foundation_model.generation.engine",
    "GenerationResult": "foundation_model.generation.engine",
    "DecodeSession": "foundation_model.generation.engine",
    "EngineOptions": "foundation_model.generation.engine",
    "TokenEvent": "foundation_model.generation.engine",
    "PromptCache": "foundation_model.generation.engine",
    "build_processors": "foundation_model.generation.sampling",
    "sample_next_tokens": "foundation_model.generation.sampling",
}

__all__ = [  # noqa: PLE0604 - lazily exported names are added from _LAZY
    "FinishReason",
    "GenerationConfig",
    "StreamChunk",
    "TextAccumulator",
    "find_stop",
    "stop_prefix_overlap",
    *_LAZY,
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
