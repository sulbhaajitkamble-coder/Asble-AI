"""Tokenizer construction from configuration profiles or saved directories."""

from __future__ import annotations

import json
from pathlib import Path

from foundation_model.core.errors import TokenizerError
from foundation_model.core.registry import Registry
from foundation_model.tokenizer.bpe import HF_TOKENIZER_FILENAME, BPETokenizer
from foundation_model.tokenizer.byte_level import ByteLevelTokenizer
from foundation_model.tokenizer.config import TokenizerConfig, load_tokenizer_config
from foundation_model.tokenizer.interface import METADATA_FILENAME, BaseTokenizer
from foundation_model.tokenizer.pretrained import PretrainedBPETokenizer

TOKENIZER_TYPES: Registry[type[BaseTokenizer]] = Registry("tokenizer type")
TOKENIZER_TYPES.register("byte_level", ByteLevelTokenizer)
TOKENIZER_TYPES.register("bpe", BPETokenizer)
TOKENIZER_TYPES.register("pretrained_bpe", PretrainedBPETokenizer)


def load_tokenizer_directory(directory: str | Path) -> BaseTokenizer:
    """Load a tokenizer saved with ``tokenizer.save(directory)``."""
    path = Path(directory)
    meta_path = path / METADATA_FILENAME
    if not meta_path.is_file():
        raise TokenizerError(f"{path} is not a saved tokenizer directory (missing {METADATA_FILENAME})")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    kind = meta.get("type")
    if kind == "byte_level":
        return ByteLevelTokenizer.from_metadata(meta)
    if kind == "bpe":
        return BPETokenizer.from_directory(path)
    if kind == "pretrained_bpe":
        return PretrainedBPETokenizer.from_directory(path)
    raise TokenizerError(f"unknown tokenizer type {kind!r} in {meta_path}")


def build_tokenizer(config: TokenizerConfig) -> BaseTokenizer:
    """Instantiate the tokenizer a :class:`TokenizerConfig` describes."""
    config.validate()
    if config.type == "byte_level":
        return ByteLevelTokenizer(
            name=config.name, normalization=config.normalization, add_bos=config.add_bos, add_eos=config.add_eos
        )
    directory = config.resolved_artifact_dir()
    assert directory is not None
    if not (directory / HF_TOKENIZER_FILENAME).is_file():
        raise TokenizerError(
            f"BPE tokenizer '{config.name}' has no trained vocabulary at {directory}. "
            "No BPE vocabulary has been trained in this project yet; tokenizer training is locked "
            "(TOKENIZER_TRAINING_ENABLED=false) and requires explicit owner approval "
            "(see docs/TOKENIZER.md). Use the 'byte_level' tokenizer meanwhile."
        )
    tokenizer = BPETokenizer.from_directory(directory)
    if tokenizer.vocab_size != config.vocab_size:
        raise TokenizerError(
            f"tokenizer at {directory} has {tokenizer.vocab_size} tokens but profile '{config.name}' "
            f"expects {config.vocab_size}"
        )
    if tokenizer.normalizer.form != config.normalization:
        raise TokenizerError(
            f"tokenizer at {directory} uses normalization {tokenizer.normalizer.form!r}, "
            f"profile expects {config.normalization!r}"
        )
    tokenizer.add_bos, tokenizer.add_eos = config.add_bos, config.add_eos
    return tokenizer


def load_tokenizer(name_or_path: str | Path | TokenizerConfig) -> BaseTokenizer:
    """Load by profile name (``byte_level``), profile YAML path, config object or saved directory."""
    if isinstance(name_or_path, TokenizerConfig):
        return build_tokenizer(name_or_path)
    path = Path(name_or_path).expanduser()
    if path.is_dir():
        return load_tokenizer_directory(path)
    return build_tokenizer(load_tokenizer_config(name_or_path))
