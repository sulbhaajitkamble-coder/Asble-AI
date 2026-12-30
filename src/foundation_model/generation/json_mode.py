"""JSON output mode: decoding that can only write one JSON object.

``GenerationConfig.json_object`` turns it on (the API's ``response_format: {"type": "json_object"}``).
A byte-level checker follows the JSON grammar (RFC 8259) as the answer grows: at each step only tokens
that keep the text the beginning of a valid JSON object can be chosen, and the answer ends as soon as
the object is closed.  What it guarantees is the *form*: an answer that ends this way parses with any
JSON parser.  It says nothing about the content, which is still the model's untrusted text, and an
answer cut short by the token or time limit is not complete JSON (its finish reason says so).

The checker is cheap because it is lazy: it looks at the tokens in order of likelihood and stops at
the first one that fits (greedy decoding) or after the :data:`CANDIDATES` most likely ones (sampling),
instead of testing a vocabulary of 150,000 tokens at every step.  When none of the tokens the sampling
filters left fit, the model's own ranking decides (:meth:`JsonConstraint.restrict`).  Special tokens and
stop tokens never fit: the answer ends when the object closes, not when the model stops.  Strings must be
valid UTF-8 (no overlong forms, no surrogates), as RFC 8259 requires.

Limits: nesting at most :data:`MAX_DEPTH` deep; outside strings at most :data:`WHITESPACE_RUN` spaces and
line breaks in a row, plus :data:`WHITESPACE_PER_LEVEL` for each open bracket (room for indentation, not
for a model that stalls in whitespace); and the top level is always an object.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch

from foundation_model.core.errors import GenerationError

__all__ = ["CANDIDATES", "MAX_DEPTH", "START", "WHITESPACE_PER_LEVEL", "WHITESPACE_RUN", "JsonConstraint",
           "TokenBytes", "feed", "is_complete"]

CANDIDATES = 64  # tokens checked per step when sampling, the most likely first
FALLBACK_BLOCK = 1024  # when none of those fits: the model's ranking is read in blocks this long
MAX_DEPTH = 32
WHITESPACE_RUN = 8  # spaces and line breaks in a row outside strings, at the top level
WHITESPACE_PER_LEVEL = 4  # and this many more for each open bracket

_WS = frozenset(b" \t\n\r")
_HEX = frozenset(b"0123456789abcdefABCDEF")
_ESCAPES = frozenset(b'"\\/bfnrt')
_LITERALS = {ord("t"): b"rue", ord("f"): b"alse", ord("n"): b"ull"}
# UTF-8 (RFC 3629): the lead byte of each character, with how many bytes follow and the range of the
# first of them, which rules out overlong forms (E0, F0), surrogates (ED) and code points past U+10FFFF (F4).
_UTF8_LEADS = {
    **{b: (1, 0x80, 0xBF) for b in range(0xC2, 0xE0)},
    0xE0: (2, 0xA0, 0xBF), **{b: (2, 0x80, 0xBF) for b in (*range(0xE1, 0xED), 0xEE, 0xEF)}, 0xED: (2, 0x80, 0x9F),
    0xF0: (3, 0x90, 0xBF), **{b: (3, 0x80, 0xBF) for b in range(0xF1, 0xF4)}, 0xF4: (3, 0x80, 0x8F),
}

# Where the checker is.  A state is (mode, open containers, in a key, detail, whitespace run).
(_START, _VALUE, _VALUE_OR_END, _KEY, _KEY_OR_END, _COLON, _AFTER, _STRING, _ESCAPE, _UNICODE, _UTF8, _NUMBER,
 _LITERAL, _DONE) = range(14)
# Where a number is: after "-", after a leading 0, in the integer part, after ".", in the fraction,
# after "e", after the exponent's sign, in the exponent.
_MINUS, _ZERO, _INT, _DOT, _FRAC, _EXP, _EXP_SIGN, _EXP_DIGITS = range(8)
_NUMBER_ENDS = frozenset({_ZERO, _INT, _FRAC, _EXP_DIGITS})

State = tuple[int, tuple[str, ...], bool, Any, int]
START: State = (_START, (), False, 0, 0)


def _closed(stack: tuple[str, ...]) -> State:
    """The state after a complete value: inside a container, or the whole object done."""
    return (_AFTER, stack, False, 0, 0) if stack else (_DONE, (), False, 0, 0)


def _step(state: State, byte: int) -> State | None:
    """``state`` after one more byte, or ``None`` when the byte cannot come next in JSON."""
    mode, stack, key, detail, ws = state
    if mode == _STRING:
        if byte == 0x22:  # the closing quote
            return (_COLON, stack, False, 0, 0) if key else _closed(stack)
        if byte == 0x5C:
            return (_ESCAPE, stack, key, 0, 0)
        if byte < 0x20:  # control characters must be escaped
            return None
        if byte < 0x80:
            return state
        follow = _UTF8_LEADS.get(byte)  # (bytes still to come, the range the next one must be in)
        return (_UTF8, stack, key, follow, 0) if follow else None
    if mode == _UTF8:
        remaining, low, high = detail
        if not low <= byte <= high:
            return None
        return (_STRING, stack, key, 0, 0) if remaining == 1 else (_UTF8, stack, key, (remaining - 1, 0x80, 0xBF), 0)
    if mode == _ESCAPE:
        if byte in _ESCAPES:
            return (_STRING, stack, key, 0, 0)
        return (_UNICODE, stack, key, 4, 0) if byte == 0x75 else None
    if mode == _UNICODE:
        if byte in _HEX:
            return (_STRING, stack, key, 0, 0) if detail == 1 else (_UNICODE, stack, key, detail - 1, 0)
        return None
    if mode == _NUMBER:
        digit = 0x30 <= byte <= 0x39
        if detail == _MINUS:
            if byte == 0x30:
                return (_NUMBER, stack, False, _ZERO, 0)
            return (_NUMBER, stack, False, _INT, 0) if digit else None
        if digit and detail in (_INT, _FRAC, _EXP_DIGITS):
            return state
        if byte == 0x2E and detail in (_ZERO, _INT):
            return (_NUMBER, stack, False, _DOT, 0)
        if byte in (0x45, 0x65) and detail in (_ZERO, _INT, _FRAC):
            return (_NUMBER, stack, False, _EXP, 0)
        if detail == _DOT:
            return (_NUMBER, stack, False, _FRAC, 0) if digit else None
        if detail == _EXP and byte in (0x2B, 0x2D):
            return (_NUMBER, stack, False, _EXP_SIGN, 0)
        if detail in (_EXP, _EXP_SIGN):
            return (_NUMBER, stack, False, _EXP_DIGITS, 0) if digit else None
        if detail in _NUMBER_ENDS:  # the number ended just before this byte (never at the top level)
            return _step(_closed(stack), byte)
        return None
    if mode == _LITERAL:
        if byte != detail[0]:
            return None
        return _closed(stack) if len(detail) == 1 else (_LITERAL, stack, False, detail[1:], 0)
    if byte in _WS:  # between tokens (and after the end, inside the token that closed the object)
        return (mode, stack, key, detail, ws + 1) if ws < WHITESPACE_RUN + WHITESPACE_PER_LEVEL * len(stack) else None
    if mode == _DONE:
        return None
    if mode == _START:
        return (_KEY_OR_END, ("o",), False, 0, 0) if byte == 0x7B else None
    if mode in (_VALUE, _VALUE_OR_END):
        if byte == 0x5D and mode == _VALUE_OR_END:
            return _closed(stack[:-1])
        if byte == 0x22:
            return (_STRING, stack, False, 0, 0)
        if byte in (0x7B, 0x5B):
            if len(stack) >= MAX_DEPTH:
                return None
            return (_KEY_OR_END, (*stack, "o"), False, 0, 0) if byte == 0x7B else (_VALUE_OR_END, (*stack, "a"), False, 0, 0)
        if byte == 0x2D:
            return (_NUMBER, stack, False, _MINUS, 0)
        if byte == 0x30:
            return (_NUMBER, stack, False, _ZERO, 0)
        if 0x31 <= byte <= 0x39:
            return (_NUMBER, stack, False, _INT, 0)
        rest = _LITERALS.get(byte)
        return (_LITERAL, stack, False, rest, 0) if rest else None
    if mode in (_KEY, _KEY_OR_END):
        if byte == 0x22:
            return (_STRING, stack, True, 0, 0)
        return _closed(stack[:-1]) if byte == 0x7D and mode == _KEY_OR_END else None
    if mode == _COLON:
        return (_VALUE, stack, False, 0, 0) if byte == 0x3A else None
    if mode == _AFTER:
        top = stack[-1]
        if byte == 0x2C:
            return (_KEY, stack, False, 0, 0) if top == "o" else (_VALUE, stack, False, 0, 0)
        if (byte == 0x7D and top == "o") or (byte == 0x5D and top == "a"):
            return _closed(stack[:-1])
    return None


def feed(state: State, data: bytes) -> State | None:
    """``state`` after ``data``, or ``None`` when ``data`` cannot come next."""
    for byte in data:
        next_state = _step(state, byte)
        if next_state is None:
            return None
        state = next_state
    return state


def is_complete(state: State) -> bool:
    return state[0] == _DONE


class TokenBytes:
    """The bytes each token writes, looked up once: ``None`` for a token that can never be part of a
    JSON answer: a special token, any added token of a pretrained vocabulary (the markers a chat
    template writes, such as ``<think>`` or ``<tool_call>``, which some vocabularies do not mark
    special: inside a JSON string the reply's parser would still read them as markers), an id the
    model may not generate, and one outside the vocabulary."""

    def __init__(self, tokenizer: Any, *, blocked: Iterable[int] = ()) -> None:
        self.tokenizer = tokenizer
        markers = {int(token.id) for token in getattr(tokenizer, "added_tokens", None) or ()}
        self.blocked = frozenset({*(int(i) for i in blocked), *markers})
        self._cache: dict[int, bytes | None] = {}

    def __call__(self, token_id: int) -> bytes | None:
        try:
            return self._cache[token_id]
        except KeyError:
            pass
        data: bytes | None = None
        if token_id not in self.blocked and 0 <= token_id < self.tokenizer.vocab_size \
                and not self.tokenizer.is_special(token_id):
            try:
                data = self.tokenizer.id_to_bytes(token_id) or None
            except Exception:  # noqa: BLE001 - a token the tokenizer cannot give bytes for is never chosen
                data = None
        self._cache[token_id] = data
        return data


class JsonConstraint:
    """One answer held to JSON: which tokens may come next, and whether the object is complete."""

    def __init__(self, token_bytes: Callable[[int], bytes | None], *, stop_ids: Iterable[int] = ()) -> None:
        self.token_bytes = token_bytes
        self.stop_ids = frozenset(int(i) for i in stop_ids)  # a stop token would end the answer unfinished
        self.state: State = START

    @property
    def complete(self) -> bool:
        return is_complete(self.state)

    def after(self, token_id: int) -> State | None:
        """The state after ``token_id``, or ``None`` when it does not fit."""
        if token_id in self.stop_ids:
            return None
        data = self.token_bytes(token_id)
        return feed(self.state, data) if data else None

    def advance(self, token_id: int) -> None:
        state = self.after(token_id)
        if state is None:
            raise GenerationError(f"token {token_id} does not continue the JSON answer")
        self.state = state

    def restrict(self, scores: torch.Tensor, raw: torch.Tensor, *, greedy: bool,
                 temperature: float = 1.0) -> torch.Tensor:
        """``scores`` (one row, after the sampling filters) with every token that does not fit set to
        ``-inf``; greedy decoding keeps only the most likely token that fits.

        When none of the tokens the filters left fits, ``raw`` (the model's own scores, before any
        filter) decides: its ranking is read in blocks of :data:`FALLBACK_BLOCK` down to the first block
        with a token that fits, and sampling draws among that block's fitting tokens by the model's scores
        at ``temperature``."""
        out = torch.full_like(scores, float("-inf"))
        finite = int(torch.isfinite(scores).sum())
        if finite:
            fits = self._fitting(torch.topk(scores, min(CANDIDATES, finite)).indices.tolist(), first=greedy)
            if fits:
                index = torch.tensor(fits, dtype=torch.long, device=scores.device)
                out[index] = scores[index]
                return out
        order = torch.argsort(raw, descending=True)
        for start in range(0, order.numel(), FALLBACK_BLOCK):
            fits = self._fitting(order[start:start + FALLBACK_BLOCK].tolist(), first=greedy)
            if fits:
                index = torch.tensor(fits, dtype=torch.long, device=scores.device)
                out[index] = 0.0 if greedy else raw[index].to(out.dtype) / max(temperature, 1e-6)
                return out
        raise GenerationError("no token of this vocabulary can continue the JSON answer")

    def _fitting(self, token_ids: list[int], *, first: bool) -> list[int]:
        """The tokens of ``token_ids`` that fit, in order (only the first with ``first``)."""
        fits = []
        for token_id in token_ids:
            if self.after(token_id) is not None:
                fits.append(token_id)
                if first:
                    break
        return fits
