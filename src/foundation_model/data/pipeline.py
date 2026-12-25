"""End-to-end preparation of a manifest into tokenized, packed shards.

    records -> quality filter -> exact dedup -> near dedup -> contamination check
            -> document-level split -> tokenize (+EOS) -> uint32 shards per split

Preparation is **not** run automatically and refuses unless the manifest is authorized
for training (license reviewed + authorized_for_training) and the caller confirms
explicitly (CLI: ``fm data prepare ... --confirm``).  The near-duplicate index is held in
memory, which bounds the corpus size one process can deduplicate (see ROADMAP).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.core.config import stable_hash, to_plain
from foundation_model.core.errors import DatasetError, UnsafeOperationError
from foundation_model.core.metadata import utc_now_iso
from foundation_model.data.contamination import ContaminationIndex
from foundation_model.data.deduplication import NearDuplicateIndex, exact_hash
from foundation_model.data.filtering import QualityFilter, QualityFilterConfig
from foundation_model.data.manifests import DatasetManifest
from foundation_model.data.packing import write_token_shard
from foundation_model.data.readers import iter_manifest
from foundation_model.data.splits import assign_split
from foundation_model.tokenizer.interface import BaseTokenizer


@dataclass
class PipelineConfig:
    split_fractions: dict[str, float] = field(default_factory=lambda: {"train": 0.99, "validation": 0.01})
    group_field: str | None = None  # split by this record field (e.g. "repo", "url") instead of record id
    quality: QualityFilterConfig = field(default_factory=QualityFilterConfig)
    exact_dedup: bool = True
    near_dedup: bool = True
    near_threshold: float = 0.8
    contamination_texts: list[str] = field(default_factory=list)
    contamination_ngram: int = 13
    contamination_min_words: int = 3  # shorter evaluation examples are too short to check
    contamination_sources: list[dict[str, Any]] = field(default_factory=list)  # files the texts came from
    drop_contaminated: bool = True
    personal_data_scan: bool = True  # look for likely personal data first; stop unless the owner reviewed it
    shard_tokens: int = 50_000_000
    max_records: int | None = None
    add_bos: bool = False


@dataclass
class PipelineReport:
    manifest: dict[str, Any]
    config_sha256: str
    tokenizer_fingerprint: str
    created_at: str = field(default_factory=utc_now_iso)
    records_read: int = 0
    filtered: Counter = field(default_factory=Counter)
    exact_duplicates: int = 0
    near_duplicates: int = 0
    contaminated: int = 0
    contamination_too_short: int = 0  # evaluation examples too short to check
    personal_data: dict[str, Any] = field(default_factory=dict)  # counts and record ids, never what was found
    kept_per_split: Counter = field(default_factory=Counter)
    tokens_per_split: Counter = field(default_factory=Counter)
    shards: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("filtered", "kept_per_split", "tokens_per_split"):
            data[key] = dict(getattr(self, key))
        return data


def prepare_dataset(
    manifest: DatasetManifest,
    tokenizer: BaseTokenizer,
    output_dir: str | Path,
    config: PipelineConfig | None = None,
    *,
    confirm: bool = False,
) -> PipelineReport:
    if not confirm:
        raise UnsafeOperationError("data preparation reads and tokenizes the whole dataset; pass confirm=True (CLI: --confirm)")
    problems = manifest.problems(check_files=True) + manifest.training_problems()
    if problems:
        raise DatasetError("manifest is not ready for training-data preparation: " + "; ".join(problems))
    config = config or PipelineConfig()
    personal: dict[str, Any] = {}
    if config.personal_data_scan:  # a first pass, so that nothing is written if the owner must review first
        from foundation_model.data.personal_data import review_message, scan_manifest

        scan = scan_manifest(manifest, max_records=config.max_records)
        if scan.flagged and not manifest.personal_data_reviewed():
            raise DatasetError(review_message(scan, manifest.provenance.contains_personal_data))
        personal = scan.to_dict()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = PipelineReport(
        manifest={"name": manifest.name, "version": manifest.version, "license": manifest.license.spdx,
                  "source": manifest.provenance.source, "files": [asdict(f) for f in manifest.files]},
        config_sha256=stable_hash(config),
        tokenizer_fingerprint=tokenizer.fingerprint(),
        personal_data=personal,
    )
    quality = QualityFilter(config.quality)
    exact_seen: set[str] = set()
    near = NearDuplicateIndex(threshold=config.near_threshold) if config.near_dedup else None
    contamination = (ContaminationIndex(config.contamination_texts, n=config.contamination_ngram,
                                        min_words=config.contamination_min_words)
                     if config.contamination_texts else None)
    if contamination is not None:
        report.contamination_too_short = len(contamination.too_short)
    buffers: dict[str, list[int]] = {name: [] for name in config.split_fractions}
    shard_index: Counter = Counter()

    def flush(split: str, force: bool = False) -> None:
        buffer = buffers[split]
        while len(buffer) >= config.shard_tokens or (force and buffer):
            piece, buffers[split] = buffer[: config.shard_tokens], buffer[config.shard_tokens :]
            buffer = buffers[split]
            path = write_token_shard(
                out / split / f"{split}-{shard_index[split]:05d}",
                piece,
                vocab_size=tokenizer.vocab_size,
                metadata={"split": split, "manifest": manifest.name, "manifest_version": manifest.version,
                          "tokenizer_fingerprint": report.tokenizer_fingerprint},
            )
            shard_index[split] += 1
            report.shards.append(str(path))

    for record in iter_manifest(manifest, max_records=config.max_records):
        report.records_read += 1
        decision = quality.check(record.text)
        if not decision.keep:
            report.filtered.update(decision.reasons)
            continue
        if config.exact_dedup:
            digest = exact_hash(record.text)
            if digest in exact_seen:
                report.exact_duplicates += 1
                continue
            exact_seen.add(digest)
        if near is not None:
            signature = near.hasher.signature(record.text)
            if near.query(signature) is not None:
                report.near_duplicates += 1
                continue
            near.add(report.records_read, signature)
        if contamination is not None and contamination.check(record.text).contaminated:
            report.contaminated += 1
            if config.drop_contaminated:
                continue
        key = str(record.data.get(config.group_field)) if config.group_field else record.record_id
        split = assign_split(key, config.split_fractions)
        ids = tokenizer.encode(record.text, add_bos=config.add_bos, add_eos=True)
        buffers[split].extend(ids)
        report.kept_per_split[split] += 1
        report.tokens_per_split[split] += len(ids)
        flush(split)
    for split in buffers:
        flush(split, force=True)
    # Provenance: record exactly how these shards were produced, next to the shards.  The
    # evaluation texts themselves stay out of the training folder: their count and hash identify them.
    plain = to_plain(config)
    plain["contamination_texts"] = {"count": len(config.contamination_texts),
                                    "sha256": stable_hash(config.contamination_texts)}
    (out / "pipeline_report.json").write_text(
        json.dumps({**report.to_dict(), "pipeline_config": plain}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report
