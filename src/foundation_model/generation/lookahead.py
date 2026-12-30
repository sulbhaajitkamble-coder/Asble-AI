"""Lookahead by copying (prompt lookup): propose the tokens that followed the newest few tokens the
last time they occurred, and let the model check several of them in one call.

A reply often repeats text it has seen: code mode rewrites a file it was shown, an answer quotes
the question or a document.  :class:`PromptLookup` finds the most recent earlier occurrence of the
reply's last ``n`` tokens (``n`` from ``max_ngram`` down to ``min_ngram``) in the prompt or the
reply, and proposes what came after it.  :class:`~foundation_model.generation.engine.DecodeSession`
then reads the chosen token and the proposals in one model call, keeps the proposals the model
would have produced itself and drops the rest from the KV cache.  On a CPU, one call over a few
tokens costs little more than a call over one, because the weights are read once either way.

* Greedy decoding gives the same tokens as without lookahead (up to floating-point rounding: a
  call over several tokens can round differently from single-token calls).
* With sampling, a proposed token is kept with the probability the model gives it; when it is
  not kept, the next token is drawn with that token removed.  The replies follow the same
  distribution, but a seed does not reproduce the reply it gives without lookahead.

Nothing is proposed when no earlier occurrence exists, so a reply that copies nothing costs no
more than before.  The number of tokens proposed grows while every proposal is kept and shrinks
after a rejected one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["LookaheadStats", "PromptLookup"]


class PromptLookup:
    """Proposes continuations by finding the newest ``n``-gram earlier in the token history."""

    def __init__(self, tokens: Sequence[int], *, max_ngram: int = 4, min_ngram: int = 2) -> None:
        if not 1 <= min_ngram <= max_ngram:
            raise ValueError("need 1 <= min_ngram <= max_ngram")
        self.tokens: list[int] = list(tokens)
        self.sizes = tuple(range(max_ngram, min_ngram - 1, -1))
        # n-gram -> the position right after its latest occurrence that ends before the newest token
        self._latest: dict[tuple[int, ...], int] = {}
        for end in range(1, len(self.tokens)):
            self._register(end)

    def _register(self, end: int) -> None:
        for n in self.sizes:
            if end >= n:
                self._latest[tuple(self.tokens[end - n:end])] = end

    def append(self, token: int) -> None:
        """Add a token to the history (the n-grams that ended before it become earlier occurrences)."""
        self._register(len(self.tokens))
        self.tokens.append(int(token))

    def propose(self, limit: int) -> list[int]:
        """Up to ``limit`` tokens that followed the longest matching n-gram last time; ``[]`` if none."""
        if limit < 1:
            return []
        length = len(self.tokens)
        for n in self.sizes:
            if length < n:
                continue
            start = self._latest.get(tuple(self.tokens[length - n:]))
            if start is not None:
                return self.tokens[start:start + limit]
        return []


@dataclass
class LookaheadStats:
    """What lookahead did in one decoding run: model calls that checked proposals, tokens proposed,
    and proposed tokens kept (each kept token is one model call saved)."""

    calls: int = 0
    proposed: int = 0
    accepted: int = 0

    def to_dict(self) -> dict[str, int]:
        return {"calls": self.calls, "proposed": self.proposed, "accepted": self.accepted}
