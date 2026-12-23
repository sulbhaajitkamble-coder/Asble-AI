"""Multimodal extension points — INTERFACE ONLY (the model is text-only)."""

from __future__ import annotations

import importlib
from typing import Any

from foundation_model.multimodal.interfaces import (
    MODALITIES,
    PLACEHOLDER_TOKENS,
    ModalityEncoder,
    ModalityInput,
    UnavailableEncoder,
)

_LAZY = {
    "MultimodalProjector": "foundation_model.multimodal.projector",
    "splice_modality_embeddings": "foundation_model.multimodal.projector",
}

__all__ = ["MODALITIES", "PLACEHOLDER_TOKENS", "ModalityEncoder", "ModalityInput", "UnavailableEncoder", *_LAZY]  # noqa: PLE0604


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
