"""Byte-level tokenizer: one token per UTF-8 byte, plus the reserved special tokens.

ID layout: ``0 .. 63`` special tokens, ``64 + b`` for byte ``b`` (``64 .. 319``).
It requires no training, covers every string, and is the default tokenizer for the DEBUG
model profile.  Sequences are long (one token per byte), so it is a development and
fallback tokenizer rather than an efficient production vocabulary.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from foundation_model.core.errors import TokenizerError
from foundation_model.tokenizer.decoder import bytes_to_unicode, unicode_to_bytes
from foundation_model.tokenizer.interface import METADATA_FILENAME, BaseTokenizer
from foundation_model.tokenizer.special_tokens import RESERVED_SPECIAL_TOKENS, SpecialTokenManifest

_HEX_TOKEN = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


class ByteLevelTokenizer(BaseTokenizer):
    """Lossless byte tokenizer with the project's special-token manifest."""

    type_name = "byte_level"
    BYTE_OFFSET = RESERVED_SPECIAL_TOKENS

    def __init__(
        self,
        *,
        name: str = "byte_level",
        manifest: SpecialTokenManifest | None = None,
        normalization: str = "none",
        add_bos: bool = True,
        add_eos: bool = False,
    ) -> None:
        super().__init__(name=name, manifest=manifest, normalization=normalization, add_bos=add_bos, add_eos=add_eos)
        if self.num_special_tokens != self.BYTE_OFFSET:
            raise TokenizerError(f"byte-level tokenizer requires exactly {self.BYTE_OFFSET} special tokens")

    @property
    def vocab_size(self) -> int:
        return self.BYTE_OFFSET + 256

    @property
    def is_trained(self) -> bool | None:
        return None  # nothing to learn: the vocabulary is fixed

    def _encode_ordinary(self, text: str) -> list[int]:
        offset = self.BYTE_OFFSET
        return [offset + b for b in text.encode("utf-8")]

    def _ordinary_token_bytes(self, token_id: int) -> bytes:
        return bytes((token_id - self.BYTE_OFFSET,))

    def _ordinary_token_string(self, token_id: int) -> str:
        return bytes_to_unicode()[token_id - self.BYTE_OFFSET]

    def _ordinary_string_to_id(self, token: str) -> int | None:
        if len(token) == 1:
            byte = unicode_to_bytes().get(token)
            return None if byte is None else self.BYTE_OFFSET + byte
        match = _HEX_TOKEN.match(token)
        if match:
            return self.BYTE_OFFSET + int(match.group(1), 16)
        return None

    def _fingerprint_payload(self) -> dict[str, Any]:
        return {"byte_offset": self.BYTE_OFFSET}

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / METADATA_FILENAME).write_text(json.dumps(self.metadata(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> ByteLevelTokenizer:
        if metadata.get("type") != cls.type_name:
            raise TokenizerError(f"metadata describes a {metadata.get('type')!r} tokenizer, not byte_level")
        tokenizer = cls(
            name=metadata.get("name", "byte_level"),
            manifest=SpecialTokenManifest.from_dict(metadata["special_tokens"]),
            normalization=metadata.get("normalization", "none"),
            add_bos=bool(metadata.get("add_bos", True)),
            add_eos=bool(metadata.get("add_eos", False)),
        )
        expected = metadata.get("fingerprint")
        if expected and expected != tokenizer.fingerprint():
            raise TokenizerError("byte-level tokenizer fingerprint mismatch: metadata is inconsistent")
        return tokenizer
