"""Neural-network architecture of the decoder-only Transformer (requires PyTorch).

Convenience names are resolved lazily (PEP 562) to avoid import cycles between the
sub-packages and to keep ``import foundation_model.architecture.<x>`` cheap.
"""

from __future__ import annotations

from typing import Any

__all__ = ["CausalLMOutput", "FoundationLM", "TransformerBackbone"]


def __getattr__(name: str) -> Any:
    if name in ("FoundationLM", "CausalLMOutput"):
        from foundation_model.architecture.model import language_model

        return getattr(language_model, name)
    if name == "TransformerBackbone":
        from foundation_model.architecture.model.transformer import TransformerBackbone

        return TransformerBackbone
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
