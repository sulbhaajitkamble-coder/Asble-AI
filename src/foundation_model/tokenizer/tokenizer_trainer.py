"""Byte-level BPE vocabulary training (approval-gated; never run during development).

:func:`train_bpe_tokenizer` is complete code, but it calls
:func:`foundation_model.training.approval.begin_training_run` *before* touching any data.
Unless the owner has satisfied every approval condition (``TOKENIZER_TRAINING_ENABLED=true``,
a dedicated tokenizer-stage training config with hardware budget and dataset manifest, an
approval record, the CLI approval flags and a passing validation report), it raises
:class:`~foundation_model.core.errors.TrainingLockedError` and reads nothing.

The trained vocabulary is converted to the project's canonical ID layout (specials
``0..63``, bytes ``64..319``, merges ``320..``) and saved with provenance metadata.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foundation_model.core.errors import TokenizerError
from foundation_model.core.metadata import utc_now_iso
from foundation_model.tokenizer.bpe import BPETokenizer, build_hf_tokenizer, parse_merges
from foundation_model.tokenizer.config import TokenizerConfig
from foundation_model.tokenizer.decoder import bytes_to_unicode
from foundation_model.tokenizer.special_tokens import DEFAULT_MANIFEST, SpecialTokenManifest
from foundation_model.training.approval import Stage, TrainingRequest, begin_training_run

if TYPE_CHECKING:  # pragma: no cover
    import tokenizers
    from tokenizers import trainers


class BoundedTexts:
    """Iterates texts while enforcing document / byte limits and counting what was read."""

    def __init__(self, texts: Iterable[str], max_documents: int | None, max_bytes: int | None) -> None:
        self._texts = texts
        self.max_documents = max_documents
        self.max_bytes = max_bytes
        self.documents = 0
        self.bytes = 0

    def __iter__(self) -> Iterator[str]:
        for text in self._texts:
            if self.max_documents is not None and self.documents >= self.max_documents:
                return
            size = len(text.encode("utf-8", errors="replace"))
            if self.max_bytes is not None and self.bytes + size > self.max_bytes:
                return
            self.documents += 1
            self.bytes += size
            yield text


def build_training_scaffold(
    tokenizer_config: TokenizerConfig, manifest: SpecialTokenManifest = DEFAULT_MANIFEST
) -> tuple[tokenizers.Tokenizer, trainers.BpeTrainer]:
    """An *untrained* HF tokenizer with the production pipeline, plus a configured trainer.

    Constructing these objects reads no data and trains nothing.
    """
    import tokenizers
    from tokenizers import pre_tokenizers, trainers

    base_vocab = {t.content: t.id for t in manifest}
    base_vocab.update({char: len(manifest) + byte for byte, char in bytes_to_unicode().items()})
    template = build_hf_tokenizer(base_vocab, [], manifest, tokenizer_config.normalization)
    hf = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token=None, fuse_unk=False, byte_fallback=False))
    if template.normalizer is not None:
        hf.normalizer = template.normalizer
    hf.pre_tokenizer = template.pre_tokenizer
    hf.decoder = template.decoder
    settings = tokenizer_config.training
    trainer = trainers.BpeTrainer(
        vocab_size=tokenizer_config.vocab_size,
        min_frequency=settings.min_frequency,
        special_tokens=manifest.contents(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        max_token_length=settings.max_token_length,
        show_progress=settings.show_progress,
    )
    return hf, trainer


def train_bpe_tokenizer(
    texts: Iterable[str],
    tokenizer_config: TokenizerConfig,
    request: TrainingRequest,
    *,
    output_dir: str | Path,
    manifest: SpecialTokenManifest = DEFAULT_MANIFEST,
    provenance: dict[str, Any] | None = None,
) -> BPETokenizer:
    """Learn a BPE vocabulary from ``texts`` — only for a fully approved request."""
    if request.stage is not Stage.TOKENIZER:
        raise TokenizerError("tokenizer training requires a request for the 'tokenizer' stage")
    if tokenizer_config.type != "bpe":
        raise TokenizerError("only 'bpe' tokenizer profiles can be trained")
    decision = begin_training_run(request)  # raises TrainingLockedError unless every check passes

    hf, trainer = build_training_scaffold(tokenizer_config, manifest)
    settings = tokenizer_config.training
    bounded = BoundedTexts(texts, settings.max_documents, settings.max_bytes)
    hf.train_from_iterator(bounded, trainer=trainer)

    merges = parse_merges(json.loads(hf.to_str())["model"]["merges"])
    record = {
        "trained_at": utc_now_iso(),
        "run_id": request.run_id,
        "config_sha256": request.config_sha256,
        "gate": decision.to_dict(),
        "documents_read": bounded.documents,
        "bytes_read": bounded.bytes,
        "min_frequency": settings.min_frequency,
        **(provenance or {}),
    }
    tokenizer = BPETokenizer(
        merges,
        name=tokenizer_config.name,
        manifest=manifest,
        normalization=tokenizer_config.normalization,
        add_bos=tokenizer_config.add_bos,
        add_eos=tokenizer_config.add_eos,
        trained=True,
        provenance=record,
    )
    if tokenizer.vocab_size != tokenizer_config.vocab_size:
        raise TokenizerError(
            f"trained vocabulary has {tokenizer.vocab_size} tokens, expected {tokenizer_config.vocab_size} "
            "(the corpus may be too small for the requested vocabulary size)"
        )
    tokenizer.save(output_dir)
    return tokenizer
