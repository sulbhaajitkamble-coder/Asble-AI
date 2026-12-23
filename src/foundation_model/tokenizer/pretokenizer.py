r"""Pre-tokenization: splitting text into pieces that BPE merges never cross.

The production pipeline (HF ``tokenizers``) applies :data:`DEFAULT_PATTERN` with the
Oniguruma regex engine.  :func:`pretokenize` is an independent, dependency-free Python
implementation of the *same* split, used as a reference in tests and by the pure-Python
BPE encoder.

Pattern alternatives, tried in order at each position::

    1. (?i:'s|'t|'re|'ve|'m|'ll|'d)            English contractions (single-char case folding)
    2. [^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+    a word, optionally preceded by one space/symbol
    3. \p{N}{1,3}                              numbers in groups of at most three digits
    4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*          punctuation/symbol runs (+ trailing newlines)
    5. \s*[\r\n]+                              whitespace ending in line breaks
    6. \s+(?!\S)                               whitespace not directly before a word
    7. \s+                                     any remaining whitespace

Compared to the familiar GPT-4-style split, letters *and combining marks* (``\p{M}``) form
words, so Devanagari (Hindi, Marathi), Tamil, Bengali, Thai and other abugidas keep their
vowel signs (matras), viramas and nuktas attached to the consonants they modify.

Unicode data: Python's ``unicodedata`` (Unicode 15.1 on Python 3.13) and Oniguruma agree
on every character assigned up to Unicode 15.1 (verified exhaustively for ``\p{L}``,
``\p{M}``, ``\p{N}`` and ``\s``); characters first assigned in later Unicode versions may
be classified differently by the two implementations.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator

DEFAULT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

#: The Unicode White_Space property — exactly what Oniguruma's ``\s`` matches.
WHITESPACE: frozenset[str] = frozenset(
    chr(cp)
    for cp in (
        0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680,
        *range(0x2000, 0x200B),
        0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
    )
)
_LINE_BREAKS = frozenset("\r\n")
_CONTRACTIONS = ("s", "t", "re", "ve", "m", "ll", "d")  # order matters (first match wins)

_LETTER_OR_MARK, _NUMBER, _SPACE, _OTHER = 1, 2, 3, 4
_class_cache: dict[str, int] = {}


def char_class(char: str) -> int:
    """Classify one character as letter/mark, number, whitespace or other."""
    cls = _class_cache.get(char)
    if cls is None:
        if char in WHITESPACE:
            cls = _SPACE
        else:
            major = unicodedata.category(char)[0]
            cls = _LETTER_OR_MARK if major in "LM" else _NUMBER if major == "N" else _OTHER
        if len(_class_cache) < 200_000:
            _class_cache[char] = cls
    return cls


def _folds_to(char: str, letter: str) -> bool:
    # Simple (single-character) case folding, matching Oniguruma's behaviour for (?i).
    return char == letter or char.casefold() == letter


def _match_end(text: str, i: int, n: int) -> int:
    """End index of the pattern match starting at ``i`` (every position starts a match)."""
    ch = text[i]

    # 1. contractions
    if ch == "'" and i + 1 < n:
        for suffix in _CONTRACTIONS:
            end = i + 1 + len(suffix)
            if end <= n and all(_folds_to(text[i + 1 + k], suffix[k]) for k in range(len(suffix))):
                return end

    cls = char_class(ch)
    # 2. optional prefix (anything but CR/LF/letter/mark/number) + letters/marks
    if cls == _LETTER_OR_MARK:
        j = i + 1
        while j < n and char_class(text[j]) == _LETTER_OR_MARK:
            j += 1
        return j
    if cls != _NUMBER and ch not in _LINE_BREAKS and i + 1 < n and char_class(text[i + 1]) == _LETTER_OR_MARK:
        j = i + 2
        while j < n and char_class(text[j]) == _LETTER_OR_MARK:
            j += 1
        return j

    # 3. up to three numbers
    if cls == _NUMBER:
        j = i + 1
        while j < n and j < i + 3 and char_class(text[j]) == _NUMBER:
            j += 1
        return j

    # 4. optional single space + run of "other" characters + trailing line breaks
    start = i + 1 if (ch == " " and i + 1 < n and char_class(text[i + 1]) == _OTHER) else i
    if char_class(text[start]) == _OTHER:
        j = start + 1
        while j < n and char_class(text[j]) == _OTHER:
            j += 1
        while j < n and text[j] in _LINE_BREAKS:
            j += 1
        return j

    # Remaining case: ``ch`` is whitespace.
    j = i
    last_break = -1
    while j < n and char_class(text[j]) == _SPACE:
        if text[j] in _LINE_BREAKS:
            last_break = j
        j += 1
    # 5. whitespace ending with line breaks
    if last_break >= 0:
        return last_break + 1
    # 6. whitespace not followed by a non-space (leave one space for the next word)
    if j == n:
        return j
    if j - i >= 2:
        return j - 1
    # 7. a single whitespace character before a non-space
    return i + 1


def iter_pretokens(text: str) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` character spans covering ``text`` contiguously."""
    i, n = 0, len(text)
    while i < n:
        end = _match_end(text, i, n)
        yield i, end
        i = end


def pretokenize(text: str) -> list[str]:
    """Split ``text`` into pre-tokens (pure-Python equivalent of :data:`DEFAULT_PATTERN`)."""
    return [text[s:e] for s, e in iter_pretokens(text)]
