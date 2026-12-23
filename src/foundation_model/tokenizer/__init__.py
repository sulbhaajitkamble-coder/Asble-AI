"""Tokenizer subsystem (torch-free).

* :class:`ByteLevelTokenizer` — lossless, training-free byte tokenizer (default).
* :class:`BPETokenizer` — byte-level BPE via HF ``tokenizers`` (vocabulary must be trained;
  training is locked by default — see :mod:`foundation_model.tokenizer.tokenizer_trainer`).

Importing this package never trains, downloads or writes anything.
"""

from __future__ import annotations

from foundation_model.tokenizer.bpe import BPETokenizer, ReferenceBPE, build_canonical_vocab
from foundation_model.tokenizer.byte_level import ByteLevelTokenizer
from foundation_model.tokenizer.config import BYTE_LEVEL_VOCAB_SIZE, TokenizerConfig, load_tokenizer_config
from foundation_model.tokenizer.decoder import IncrementalDecoder, bytes_to_unicode
from foundation_model.tokenizer.interface import BaseTokenizer
from foundation_model.tokenizer.normalizer import TextNormalizer
from foundation_model.tokenizer.postprocessor import PaddedBatch, pad_batch, truncate
from foundation_model.tokenizer.pretokenizer import DEFAULT_PATTERN, pretokenize
from foundation_model.tokenizer.special_tokens import (
    DEFAULT_MANIFEST,
    RESERVED_SPECIAL_TOKENS,
    SpecialToken,
    SpecialTokenManifest,
)
from foundation_model.tokenizer.tokenizer_registry import build_tokenizer, load_tokenizer, load_tokenizer_directory

__all__ = [
    "BYTE_LEVEL_VOCAB_SIZE",
    "DEFAULT_MANIFEST",
    "DEFAULT_PATTERN",
    "RESERVED_SPECIAL_TOKENS",
    "BPETokenizer",
    "BaseTokenizer",
    "ByteLevelTokenizer",
    "IncrementalDecoder",
    "PaddedBatch",
    "ReferenceBPE",
    "SpecialToken",
    "SpecialTokenManifest",
    "TextNormalizer",
    "TokenizerConfig",
    "build_canonical_vocab",
    "build_tokenizer",
    "bytes_to_unicode",
    "load_tokenizer",
    "load_tokenizer_config",
    "load_tokenizer_directory",
    "pad_batch",
    "pretokenize",
    "truncate",
]
