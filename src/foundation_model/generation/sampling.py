"""Building the processor pipeline and drawing the next token."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

from foundation_model.core.errors import GenerationError
from foundation_model.generation.config import GenerationConfig
from foundation_model.generation.processors import (
    LogitsProcessorList,
    MinNewTokensProcessor,
    PresenceFrequencyPenaltyProcessor,
    SuppressTokensProcessor,
)
from foundation_model.generation.repetition_penalty import RepetitionPenaltyProcessor
from foundation_model.generation.temperature import TemperatureProcessor
from foundation_model.generation.top_k import TopKProcessor
from foundation_model.generation.top_p import MinPProcessor, TopPProcessor


def build_processors(
    config: GenerationConfig,
    *,
    vocab_size: int,
    device: torch.device,
    suppress_ids: Iterable[int],
    stop_ids: Iterable[int],
) -> LogitsProcessorList:
    """Order: penalties -> hard suppression -> min-length -> temperature -> top-k -> top-p -> min-p."""
    processors = LogitsProcessorList()
    if config.repetition_penalty != 1.0:
        processors.append(RepetitionPenaltyProcessor(config.repetition_penalty))
    if config.presence_penalty or config.frequency_penalty:
        processors.append(PresenceFrequencyPenaltyProcessor(config.presence_penalty, config.frequency_penalty))
    processors.append(SuppressTokensProcessor(suppress_ids, vocab_size, device))
    if config.min_new_tokens > 0:
        processors.append(MinNewTokensProcessor(config.min_new_tokens, stop_ids, vocab_size, device))
    if not config.greedy:
        if config.temperature != 1.0:
            processors.append(TemperatureProcessor(config.temperature))
        if config.top_k > 0:
            processors.append(TopKProcessor(config.top_k))
        if config.top_p < 1.0:
            processors.append(TopPProcessor(config.top_p))
        if config.min_p > 0.0:
            processors.append(MinPProcessor(config.min_p))
    return processors


def make_generators(seeds: Sequence[int], device: torch.device) -> list[torch.Generator]:
    """One RNG per row, so a request's samples do not depend on its batch neighbours."""
    generators = []
    for seed in seeds:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        generators.append(generator)
    return generators


def sample_next_tokens(
    scores: torch.Tensor, *, greedy: bool, generators: Sequence[torch.Generator] | None = None
) -> torch.Tensor:
    """Pick one token per row from processed scores ``(B, V)``."""
    if scores.dim() != 2:
        raise GenerationError(f"scores must have shape (batch, vocab), got {tuple(scores.shape)}")
    if not torch.isfinite(scores).any(dim=-1).all():
        raise GenerationError("every token was suppressed for at least one sequence")
    if greedy:
        return scores.argmax(dim=-1)
    probs = torch.softmax(scores, dim=-1)
    if generators is None:
        return torch.multinomial(probs, 1).squeeze(-1)
    if len(generators) != scores.shape[0]:
        raise GenerationError("need exactly one generator per row")
    rows = [torch.multinomial(probs[i], 1, generator=g) for i, g in enumerate(generators)]
    return torch.cat(rows)
