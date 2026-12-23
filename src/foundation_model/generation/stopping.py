"""Stop conditions and finish reasons."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum


class FinishReason(str, Enum):
    STOP = "stop"  # EOS / stop token / stop sequence
    LENGTH = "length"  # max_new_tokens reached
    CONTEXT_LENGTH = "context_length"  # the model's max_seq_len was reached first
    TIME_LIMIT = "time_limit"  # max_time_seconds elapsed


def find_stop(text: str, stops: Sequence[str], search_from: int = 0) -> int | None:
    """Earliest index ``>= search_from`` at which any stop sequence starts."""
    best: int | None = None
    for stop in stops:
        index = text.find(stop, search_from)
        if index != -1 and (best is None or index < best):
            best = index
    return best


def stop_prefix_overlap(text: str, stops: Sequence[str]) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a stop sequence.

    Streaming must hold this many characters back: they might become part of a stop
    sequence once more tokens arrive.
    """
    best = 0
    for stop in stops:
        for k in range(min(len(stop) - 1, len(text)), best, -1):
            if text.endswith(stop[:k]):
                best = k
                break
    return best
