"""Text normalization applied before tokenization.

The default is ``none``: byte-level tokenization is then exactly lossless
(``decode(encode(text)) == text`` for every valid string).  ``NFC`` canonically composes
characters (``e`` + combining acute -> ``é``) and ``NFKC`` additionally folds compatibility
forms (full-width letters, ligatures, superscripts) — useful for some corpora but lossy.
"""

from __future__ import annotations

import unicodedata
from typing import Literal, cast

from foundation_model.core.errors import TokenizerInputError

NormalizationForm = Literal["none", "NFC", "NFKC"]
_FORMS = ("none", "NFC", "NFKC")


def find_lone_surrogate(text: str) -> int | None:
    """Index of the first lone surrogate code point in ``text`` (not encodable as UTF-8)."""
    for index, char in enumerate(text):
        if "\ud800" <= char <= "\udfff":
            return index
    return None


def ensure_encodable(text: str, errors: str = "strict") -> str:
    """Validate that ``text`` is encodable as UTF-8.

    ``errors="strict"`` raises :class:`TokenizerInputError` on lone surrogates;
    ``errors="replace"`` substitutes U+FFFD.
    """
    if not isinstance(text, str):
        raise TokenizerInputError(f"expected str, got {type(text).__name__}")
    position = find_lone_surrogate(text)
    if position is None:
        return text
    if errors == "replace":
        return "".join("\ufffd" if "\ud800" <= c <= "\udfff" else c for c in text)
    raise TokenizerInputError(
        f"text contains a lone surrogate U+{ord(text[position]):04X} at index {position}; "
        "it cannot be encoded as UTF-8 (pass errors='replace' to substitute U+FFFD)"
    )


class TextNormalizer:
    """Unicode normalization step (``none`` | ``NFC`` | ``NFKC``)."""

    def __init__(self, form: str = "none") -> None:
        if form not in _FORMS:
            raise ValueError(f"unknown normalization form {form!r}; choose from {_FORMS}")
        self.form = form

    def __call__(self, text: str) -> str:
        if self.form == "none" or text.isascii():
            return text
        return unicodedata.normalize(cast(Literal["NFC", "NFKC"], self.form), text)

    @property
    def lossless(self) -> bool:
        return self.form == "none"

    def __repr__(self) -> str:
        return f"TextNormalizer(form={self.form!r})"
