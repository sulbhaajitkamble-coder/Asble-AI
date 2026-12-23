"""Byte <-> printable-character mapping and streaming (incremental) detokenization."""

from __future__ import annotations

import codecs
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from foundation_model.tokenizer.interface import BaseTokenizer


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """Reversible map from the 256 byte values to printable Unicode characters.

    This is the standard byte-level BPE alphabet (as introduced with GPT-2): printable
    Latin-1 bytes map to themselves, the remaining 68 bytes (controls, space, NBSP, soft
    hyphen, ...) map to ``U+0100 ..``.  It lets BPE vocabularies be stored as JSON strings
    while covering every possible byte, hence every UTF-8 string.
    """
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    mapping: dict[int, str] = {}
    extra = 0
    for byte in range(256):
        if byte in printable:
            mapping[byte] = chr(byte)
        else:
            mapping[byte] = chr(256 + extra)
            extra += 1
    return mapping


@lru_cache(maxsize=1)
def unicode_to_bytes() -> dict[str, int]:
    return {char: byte for byte, char in bytes_to_unicode().items()}


def token_string_to_bytes(token: str) -> bytes:
    """Convert a byte-level token string (e.g. ``'Ġhello'``) back to raw bytes."""
    table = unicode_to_bytes()
    try:
        return bytes(table[ch] for ch in token)
    except KeyError as exc:
        raise ValueError(f"{token!r} is not a byte-level token string") from exc


def bytes_to_token_string(data: bytes) -> str:
    table = bytes_to_unicode()
    return "".join(table[b] for b in data)


class IncrementalDecoder:
    """Streaming detokenizer.

    Tokens may split multi-byte UTF-8 characters (e.g. one Devanagari letter or an emoji is
    3–4 bytes).  This decoder buffers incomplete sequences and only returns completed
    text, so streamed output never contains spurious replacement characters.  Invariant::

        "".join(dec.push(t) for t in ids) + dec.flush() == tokenizer.decode(ids, skip_special=...)
    """

    def __init__(self, tokenizer: BaseTokenizer, *, skip_special: bool = True) -> None:
        self._tokenizer = tokenizer
        self._skip_special = skip_special
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id: int) -> str:
        """Add one token; return the newly completed text (possibly empty)."""
        tok = self._tokenizer
        tok.validate_ids([token_id])
        if tok.is_special(token_id):
            pending = self._utf8.decode(b"", final=True)  # an interrupted character becomes U+FFFD
            self._utf8.reset()
            if self._skip_special:
                return pending
            return pending + tok.special_content(token_id)
        return self._utf8.decode(tok.id_to_bytes(token_id), final=False)

    def push_many(self, token_ids: list[int]) -> str:
        return "".join(self.push(t) for t in token_ids)

    def flush(self) -> str:
        """Return any buffered bytes (an incomplete final character becomes U+FFFD)."""
        text = self._utf8.decode(b"", final=True)
        self._utf8.reset()
        return text

    @property
    def has_pending_bytes(self) -> bool:
        buffered, _flag = self._utf8.getstate()
        return bool(buffered)
