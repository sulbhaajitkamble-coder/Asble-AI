"""Streaming readers for local data files (text, JSONL, CSV, Parquet, conversations, preferences)."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.core.errors import DatasetError
from foundation_model.data.manifests import DatasetManifest

csv.field_size_limit(16 * 1024 * 1024)


@dataclass
class Record:
    """One example.  ``text`` for plain corpora; ``data`` keeps the structured fields."""

    record_id: str
    text: str
    source: str
    data: dict[str, Any] = field(default_factory=dict)


def _jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8", errors="strict") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
            if not isinstance(obj, dict):
                raise DatasetError(f"{path}:{line_no}: each line must be a JSON object")
            yield line_no, obj


def read_file(path: Path, file_format: str, *, text_field: str = "text") -> Iterator[Record]:
    if file_format == "text":
        text = path.read_text(encoding="utf-8")
        yield Record(f"{path.name}", text, str(path))
    elif file_format == "jsonl":
        for line_no, obj in _jsonl(path):
            value = obj.get(text_field)
            if not isinstance(value, str):
                raise DatasetError(f"{path}:{line_no}: field {text_field!r} must be a string")
            yield Record(str(obj.get("id", f"{path.name}:{line_no}")), value, f"{path}:{line_no}", obj)
    elif file_format in ("conversations", "preferences"):
        for line_no, obj in _jsonl(path):
            yield Record(str(obj.get("id", f"{path.name}:{line_no}")), "", f"{path}:{line_no}", obj)
    elif file_format == "csv":
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or text_field not in reader.fieldnames:
                raise DatasetError(f"{path}: CSV has no column {text_field!r}")
            for row_no, row in enumerate(reader, 2):
                yield Record(str(row.get("id") or f"{path.name}:{row_no}"), row[text_field] or "", f"{path}:{row_no}", dict(row))
    elif file_format == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise DatasetError("reading Parquet requires the optional 'pyarrow' package (not installed)") from exc
        table = pq.ParquetFile(path)
        index = 0
        for batch in table.iter_batches(columns=None):
            for row in batch.to_pylist():
                index += 1
                text = row.get(text_field)
                if not isinstance(text, str):
                    raise DatasetError(f"{path} row {index}: field {text_field!r} must be a string")
                yield Record(str(row.get("id", f"{path.name}:{index}")), text, f"{path}#{index}", row)
    elif file_format == "tokens":
        raise DatasetError(f"{path}: 'tokens' files are packed token shards; read them with data.packing.TokenShard")
    else:
        raise DatasetError(f"unknown format {file_format!r}")


def iter_manifest(manifest: DatasetManifest, *, max_records: int | None = None) -> Iterator[Record]:
    """Stream every record of every file in the manifest (local files only)."""
    count = 0
    for entry in manifest.files:
        for record in read_file(manifest.resolve(entry), entry.format, text_field=manifest.text_field):
            yield record
            count += 1
            if max_records is not None and count >= max_records:
                return
