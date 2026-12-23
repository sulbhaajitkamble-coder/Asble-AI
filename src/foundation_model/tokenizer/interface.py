"""Abstract tokenizer interface shared by all tokenizer implementations.

Every tokenizer maps text to integer IDs and back with these guarantees:

* IDs ``0 .. 63`` are the special tokens of :mod:`~foundation_model.tokenizer.special_tokens`.
* ``encode`` never produces special-token IDs from text unless ``allow_special`` permits
  it explicitly (prompt-injection safety for untrusted input).
* ``decode`` never raises on valid IDs: invalid UTF-8 byte sequences decode to U+FFFD.
* With ``normalization="none"``, ``decode(encode(text, add_bos=False)) == text`` for every
  string without lone surrogates.
"""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar

from foundation_model.core.errors import TokenizerInputError
from foundation_model.tokenizer.decoder import IncrementalDecoder
from foundation_model.tokenizer.normalizer import TextNormalizer, ensure_encodable
from foundation_model.tokenizer.special_tokens import DEFAULT_MANIFEST, SpecialTokenManifest

AllowSpecial = bool | Iterable[str]

METADATA_FILENAME = "fm_tokenizer.json"
METADATA_FORMAT_VERSION = 1


def _as_int_list(ids: Any) -> list[int]:
    if hasattr(ids, "tolist"):  # torch / numpy tensors
        ids = ids.tolist()
    result = []
    for value in ids:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TokenizerInputError(f"token IDs must be integers, got {value!r} ({type(value).__name__})")
        result.append(value)
    return result


class BaseTokenizer(ABC):
    """Common behaviour: special-token handling, BOS/EOS, validation, decoding."""

    type_name: ClassVar[str] = "base"

    def __init__(
        self,
        *,
        name: str,
        manifest: SpecialTokenManifest | None = None,
        normalization: str = "none",
        add_bos: bool = True,
        add_eos: bool = False,
    ) -> None:
        self.name = name
        self.manifest = manifest or DEFAULT_MANIFEST
        self.normalizer = TextNormalizer(normalization)
        self.add_bos = add_bos
        self.add_eos = add_eos
        self._num_special = len(self.manifest)
        self._special_regex_cache: dict[frozenset[str], re.Pattern[str]] = {}

    # ------------------------------------------------------------------ abstract API
    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Total number of token IDs (special + ordinary)."""

    @abstractmethod
    def _encode_ordinary(self, text: str) -> list[int]:
        """Encode already-normalized text; never emits special-token IDs."""

    @abstractmethod
    def _ordinary_token_bytes(self, token_id: int) -> bytes:
        """Raw bytes of a non-special token."""

    @abstractmethod
    def _ordinary_token_string(self, token_id: int) -> str:
        """Display string of a non-special token (byte-level alphabet)."""

    @abstractmethod
    def _ordinary_string_to_id(self, token: str) -> int | None:
        """Inverse of :meth:`_ordinary_token_string`."""

    @abstractmethod
    def _fingerprint_payload(self) -> dict[str, Any]:
        """Implementation-specific content that determines the ID mapping."""

    @abstractmethod
    def save(self, directory: str | Path) -> Path:
        """Persist the tokenizer to ``directory``; returns the directory path."""

    @property
    def is_trained(self) -> bool | None:
        """Whether the vocabulary was learned from data (``None``: not applicable)."""
        return None

    # ------------------------------------------------------------------ special tokens
    @property
    def num_special_tokens(self) -> int:
        return self._num_special

    @property
    def bos_id(self) -> int:
        return self.manifest.bos_id

    @property
    def eos_id(self) -> int:
        return self.manifest.eos_id

    @property
    def pad_id(self) -> int:
        return self.manifest.pad_id

    @property
    def unk_id(self) -> int:
        return self.manifest.unk_id

    def special_id(self, name: str) -> int:
        """ID of a special token given its name (``"end_of_turn"``) or content."""
        token = self.manifest.by_content(name)
        return token.id if token is not None else self.manifest.id(name)

    def is_special(self, token_id: int) -> bool:
        return 0 <= token_id < self._num_special

    def special_content(self, token_id: int) -> str:
        return self.manifest.tokens[token_id].content

    def non_generatable_ids(self) -> frozenset[int]:
        """Special tokens that generation must never sample (see the manifest)."""
        return self.manifest.non_generatable_ids()

    def contains_special_text(self, text: str) -> list[str]:
        """Special-token strings literally present in ``text`` (e.g. for injection audits)."""
        return [content for content in self.manifest.contents() if content in text]

    def _special_regex(self, allowed: frozenset[str]) -> re.Pattern[str]:
        pattern = self._special_regex_cache.get(allowed)
        if pattern is None:
            alternatives = sorted(allowed, key=len, reverse=True)
            pattern = re.compile("(" + "|".join(re.escape(a) for a in alternatives) + ")")
            self._special_regex_cache[allowed] = pattern
        return pattern

    def _allowed_special(self, allow_special: AllowSpecial) -> frozenset[str]:
        if allow_special is True:
            return frozenset(self.manifest.contents())
        if allow_special is False or allow_special is None:
            return frozenset()
        if isinstance(allow_special, str):
            raise TokenizerInputError("allow_special must be a bool or a collection of token names/contents")
        ids = self.manifest.resolve(allow_special)
        return frozenset(self.manifest.tokens[i].content for i in ids)

    # ------------------------------------------------------------------ encoding
    def encode(
        self,
        text: str,
        *,
        add_bos: bool | None = None,
        add_eos: bool | None = None,
        allow_special: AllowSpecial = False,
        errors: str = "strict",
    ) -> list[int]:
        """Encode ``text`` to token IDs.

        Args:
            add_bos / add_eos: override the tokenizer's defaults.
            allow_special: ``False`` (default) encodes special-token look-alikes as plain text;
                ``True`` recognizes all special tokens; a collection of names/contents
                recognizes only those.
            errors: ``strict`` rejects lone surrogates; ``replace`` substitutes U+FFFD.
        """
        text = ensure_encodable(text, errors)
        ids: list[int] = []
        if self.add_bos if add_bos is None else add_bos:
            ids.append(self.bos_id)
        allowed = self._allowed_special(allow_special)
        if allowed:
            for index, part in enumerate(self._special_regex(allowed).split(text)):
                if index % 2:  # odd parts are the captured special tokens
                    token = self.manifest.by_content(part)
                    assert token is not None
                    ids.append(token.id)
                elif part:
                    ids.extend(self._encode_ordinary(self.normalizer(part)))
        elif text:
            ids.extend(self._encode_ordinary(self.normalizer(text)))
        if self.add_eos if add_eos is None else add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool | None = None,
        add_eos: bool | None = None,
        allow_special: AllowSpecial = False,
        errors: str = "strict",
    ) -> list[list[int]]:
        return [
            self.encode(t, add_bos=add_bos, add_eos=add_eos, allow_special=allow_special, errors=errors) for t in texts
        ]

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text, add_bos=False, add_eos=False))

    # ------------------------------------------------------------------ decoding
    def validate_ids(self, ids: Any) -> list[int]:
        values = _as_int_list(ids)
        if values:
            low, high = min(values), max(values)
            if low < 0 or high >= self.vocab_size:
                raise TokenizerInputError(
                    f"token ID out of range: observed [{low}, {high}], valid [0, {self.vocab_size - 1}]"
                )
        return values

    def decode(self, ids: Any, *, skip_special: bool = False) -> str:
        """Decode token IDs to text (invalid UTF-8 becomes U+FFFD; never raises on valid IDs)."""
        values = self.validate_ids(ids)
        parts: list[str] = []
        buffer = bytearray()
        for token_id in values:
            if token_id < self._num_special:
                if buffer:
                    parts.append(buffer.decode("utf-8", errors="replace"))
                    buffer.clear()
                if not skip_special:
                    parts.append(self.manifest.tokens[token_id].content)
            else:
                buffer += self._ordinary_token_bytes(token_id)
        if buffer:
            parts.append(buffer.decode("utf-8", errors="replace"))
        return "".join(parts)

    def decode_batch(self, batch: Sequence[Any], *, skip_special: bool = False) -> list[str]:
        return [self.decode(ids, skip_special=skip_special) for ids in batch]

    def incremental_decoder(self, *, skip_special: bool = True) -> IncrementalDecoder:
        return IncrementalDecoder(self, skip_special=skip_special)

    # ------------------------------------------------------------------ vocabulary
    def id_to_token(self, token_id: int) -> str:
        self.validate_ids([token_id])
        if self.is_special(token_id):
            return self.special_content(token_id)
        return self._ordinary_token_string(token_id)

    def token_to_id(self, token: str) -> int | None:
        special = self.manifest.by_content(token)
        if special is not None:
            return special.id
        return self._ordinary_string_to_id(token)

    def id_to_bytes(self, token_id: int) -> bytes:
        """Raw bytes of a token (special tokens: the UTF-8 of their content string)."""
        self.validate_ids([token_id])
        if self.is_special(token_id):
            return self.special_content(token_id).encode("utf-8")
        return self._ordinary_token_bytes(token_id)

    # ------------------------------------------------------------------ identity
    def fingerprint(self) -> str:
        """SHA-256 over everything that determines the text <-> ID mapping."""
        payload = {
            "type": self.type_name,
            "vocab_size": self.vocab_size,
            "normalization": self.normalizer.form,
            "special_tokens": self.manifest.fingerprint(),
            "impl": self._fingerprint_payload(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def metadata(self) -> dict[str, Any]:
        """Serializable description written next to saved tokenizers."""
        return {
            "format_version": METADATA_FORMAT_VERSION,
            "type": self.type_name,
            "name": self.name,
            "vocab_size": self.vocab_size,
            "normalization": self.normalizer.form,
            "add_bos": self.add_bos,
            "add_eos": self.add_eos,
            "trained": self.is_trained,
            "fingerprint": self.fingerprint(),
            "special_tokens": self.manifest.to_dict(),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type_name,
            "vocab_size": self.vocab_size,
            "special_tokens": self.num_special_tokens,
            "normalization": self.normalizer.form,
            "lossless": self.normalizer.lossless,
            "add_bos": self.add_bos,
            "add_eos": self.add_eos,
            "trained_vocabulary": self.is_trained,
            "fingerprint": self.fingerprint(),
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, vocab_size={self.vocab_size}, normalization={self.normalizer.form!r})"
