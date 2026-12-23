"""Streaming text assembly: incremental UTF-8 decoding plus stop-sequence hold-back."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from foundation_model.generation.stopping import find_stop, stop_prefix_overlap
from foundation_model.tokenizer.interface import BaseTokenizer


class TextAccumulator:
    """Turns a token stream into display-safe text deltas.

    Guarantees:

    * no delta ever contains a partial UTF-8 character;
    * no delta ever contains (any part of) a stop sequence;
    * the concatenation of all deltas (including :meth:`finish`) equals :attr:`text`,
      the full decoded output truncated before the first stop sequence.
    """

    def __init__(self, tokenizer: BaseTokenizer, stop_sequences: Sequence[str] = (), *, skip_special: bool = True) -> None:
        self._decoder = tokenizer.incremental_decoder(skip_special=skip_special)
        self._stops = [s for s in stop_sequences if s]
        self._max_stop = max((len(s) for s in self._stops), default=0)
        self.text = ""
        self._emitted = 0
        self.stopped = False
        self.finished = False

    def push(self, token_id: int) -> str:
        """Consume one token; return newly displayable text."""
        if self.stopped or self.finished:
            return ""
        return self._advance(self._decoder.push(token_id), final=False)

    def finish(self) -> str:
        """End of generation: flush buffered bytes and release held-back text."""
        if self.finished:
            return ""
        self.finished = True
        if self.stopped:
            return ""
        return self._advance(self._decoder.flush(), final=True)

    def _advance(self, delta: str, *, final: bool) -> str:
        if delta:
            previous = len(self.text)
            self.text += delta
            if self._stops:
                hit = find_stop(self.text, self._stops, max(0, previous - self._max_stop + 1))
                if hit is not None:
                    self.text = self.text[:hit]
                    self.stopped = True
                    final = True
        safe_end = len(self.text) if (final or not self._stops) else len(self.text) - stop_prefix_overlap(self.text, self._stops)
        if safe_end <= self._emitted:
            return ""
        out = self.text[self._emitted : safe_end]
        self._emitted = safe_end
        return out


@dataclass
class StreamChunk:
    """One streamed update for a single sequence."""

    text: str
    token_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    warning: str | None = None
