"""Temperature scaling."""

from __future__ import annotations

import torch

from foundation_model.generation.processors import DecodingState, LogitsProcessor


class TemperatureProcessor(LogitsProcessor):
    """Divide scores by ``temperature`` (> 0).  ``< 1`` sharpens, ``> 1`` flattens.

    ``temperature == 0`` means greedy decoding and is handled by the sampler, not here.
    """

    def __init__(self, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be > 0 for the temperature processor")
        self.temperature = temperature

    def __call__(self, scores: torch.Tensor, state: DecodingState) -> torch.Tensor:
        if self.temperature == 1.0:
            return scores
        return scores / self.temperature
