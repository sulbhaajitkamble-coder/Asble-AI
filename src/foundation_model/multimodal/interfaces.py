"""Multimodal extension points — INTERFACE ONLY.

The model is **text-only**.  No image, audio or video encoder exists in this project and
none is downloaded.  What exists:

* the reserved special tokens (``<|image|>``, ``<|audio|>``, ``<|video_frame|>`` and
  start/end markers) so future multimodal data has stable IDs;
* the :class:`ModalityEncoder` protocol a future encoder must implement;
* :class:`~foundation_model.multimodal.projector.MultimodalProjector` and
  :func:`~foundation_model.multimodal.projector.splice_modality_embeddings` — real,
  tested tensor plumbing for inserting encoder features at placeholder positions.

Nothing here makes the model understand images, audio or video.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

MODALITIES = ("image", "audio", "video")
PLACEHOLDER_TOKENS = {"image": "image", "audio": "audio", "video": "video_frame"}


@dataclass
class ModalityInput:
    modality: str
    data: Any  # raw bytes / array; interpretation is the encoder's job
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(f"unknown modality {self.modality!r}")


class ModalityEncoder(Protocol):
    """Turns raw inputs of one modality into feature sequences ``(N, T_m, d_enc)``."""

    modality: str
    output_dim: int

    def num_placeholder_tokens(self, item: ModalityInput) -> int: ...

    def encode(self, items: list[ModalityInput]) -> Any: ...


class UnavailableEncoder:
    """Stands in for an encoder that does not exist yet; always refuses."""

    output_dim = 0

    def __init__(self, modality: str) -> None:
        self.modality = modality

    def num_placeholder_tokens(self, item: ModalityInput) -> int:
        raise NotImplementedError(self._message())

    def encode(self, items: list[ModalityInput]) -> Any:
        raise NotImplementedError(self._message())

    def _message(self) -> str:
        return (
            f"no {self.modality} encoder is implemented: this model is text-only. "
            "Multimodal support is an interface for future work (see docs/ROADMAP.md)."
        )
