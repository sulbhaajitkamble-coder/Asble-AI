"""Tokenizer configuration (torch-free)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from foundation_model.core.config import (
    apply_overrides,
    find_config_dir,
    from_dict,
    load_yaml,
    resolve_config_path,
    to_plain,
)
from foundation_model.core.errors import ConfigError
from foundation_model.tokenizer.special_tokens import RESERVED_SPECIAL_TOKENS

BYTE_LEVEL_VOCAB_SIZE = RESERVED_SPECIAL_TOKENS + 256


@dataclass
class TokenizerTrainingSettings:
    """Settings consumed only by the (approval-gated) BPE trainer.

    Nothing here is used at tokenization time.  ``max_bytes`` bounds the amount of text a
    future training run may read, so a run cannot silently consume an unbounded corpus.
    """

    min_frequency: int = 2
    max_token_length: int | None = 32
    max_documents: int | None = None
    max_bytes: int | None = 10_000_000_000
    show_progress: bool = True


@dataclass
class TokenizerConfig:
    """Selects and parameterizes a tokenizer.

    ``type``:
      * ``byte_level`` — 64 reserved special tokens + 256 byte tokens.  Needs no training,
        covers every UTF-8 string, and is exactly lossless (with ``normalization: none``).
      * ``bpe`` — byte-level BPE (HF ``tokenizers``) loaded from ``artifact_dir``.  The
        vocabulary must be *trained*; no BPE artifact is trained or shipped in this phase.
    """

    name: str = "byte_level"
    description: str = ""
    type: Literal["byte_level", "bpe"] = "byte_level"
    vocab_size: int = BYTE_LEVEL_VOCAB_SIZE
    artifact_dir: str | None = None
    normalization: Literal["none", "NFC", "NFKC"] = "none"
    add_bos: bool = True
    add_eos: bool = False
    pretokenizer: Literal["default"] = "default"
    training: TokenizerTrainingSettings = field(default_factory=TokenizerTrainingSettings)

    def validate(self) -> TokenizerConfig:
        if not self.name.strip():
            raise ConfigError("tokenizer name must be non-empty")
        if self.type == "byte_level":
            if self.vocab_size != BYTE_LEVEL_VOCAB_SIZE:
                raise ConfigError(f"byte_level tokenizers have exactly {BYTE_LEVEL_VOCAB_SIZE} tokens")
        else:
            if self.vocab_size <= BYTE_LEVEL_VOCAB_SIZE:
                raise ConfigError(f"bpe vocab_size must exceed {BYTE_LEVEL_VOCAB_SIZE} (specials + bytes)")
            if not self.artifact_dir:
                raise ConfigError("bpe tokenizers require artifact_dir")
        t = self.training
        if t.min_frequency < 1:
            raise ConfigError("training.min_frequency must be >= 1")
        if t.max_token_length is not None and t.max_token_length < 1:
            raise ConfigError("training.max_token_length must be >= 1")
        for name in ("max_documents", "max_bytes"):
            value = getattr(t, name)
            if value is not None and value < 1:
                raise ConfigError(f"training.{name} must be >= 1")
        return self

    def resolved_artifact_dir(self) -> Path | None:
        """Absolute artifact directory (relative paths are resolved against the repo root)."""
        if self.artifact_dir is None:
            return None
        path = Path(self.artifact_dir).expanduser()
        if not path.is_absolute():
            path = find_config_dir().parent / path
        return path.resolve()

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenizerConfig:
        return from_dict(cls, data).validate()


def load_tokenizer_config(name_or_path: str | Path, overrides: Sequence[str] | None = None) -> TokenizerConfig:
    """Load a tokenizer profile by name (``byte_level``, ``bpe_32k``, ...) or YAML path."""
    data = apply_overrides(load_yaml(resolve_config_path(name_or_path, "tokenizer")), overrides)
    if "tokenizer" in data and len(data) == 1:
        data = data["tokenizer"]
    return TokenizerConfig.from_dict(data)
