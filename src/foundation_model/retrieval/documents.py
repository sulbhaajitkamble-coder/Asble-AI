"""Loading local documents and splitting them into citable chunks."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.core.errors import DatasetError, UnsafeOperationError

TEXT_SUFFIXES = (".txt", ".md", ".rst")
JSONL_SUFFIXES = (".jsonl",)
MAX_DOCUMENT_BYTES = 20 * 1024 * 1024


@dataclass
class Document:
    doc_id: str
    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    source: str
    start: int  # character offsets into the document text
    end: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _doc_id(source: str, text: str) -> str:
    return hashlib.sha256(f"{source}\0{text}".encode("utf-8", "replace")).hexdigest()[:16]


def document_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """The files :func:`load_documents` reads for ``paths``, in its order: each text, Markdown or JSONL file
    named, and those in each folder named (sorted, read recursively).  Files of other kinds are skipped."""
    for raw in paths:
        if re.match(r"^[a-z][a-z0-9+.-]*://", str(raw), re.IGNORECASE):
            raise UnsafeOperationError(f"refusing remote source {raw!r}: retrieval only indexes local files")
        path = Path(raw)
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        yield from (file for file in files if file.suffix.lower() in TEXT_SUFFIXES + JSONL_SUFFIXES)


def load_documents(paths: Iterable[str | Path], *, text_field: str = "text", max_bytes: int = MAX_DOCUMENT_BYTES) -> Iterator[Document]:
    """Yield documents from local text/Markdown files and JSONL files (one doc per line)."""
    for file in document_files(paths):
        suffix = file.suffix.lower()
        if file.stat().st_size > max_bytes:
            raise DatasetError(f"{file} is larger than {max_bytes} bytes")
        if suffix in TEXT_SUFFIXES:
            text = file.read_text(encoding="utf-8", errors="replace")
            yield Document(_doc_id(str(file), text), text, str(file))
            continue
        with file.open(encoding="utf-8", errors="replace") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetError(f"{file}:{line_no}: invalid JSON ({exc.msg})") from exc
                if not isinstance(record, dict):
                    raise DatasetError(f"{file}:{line_no}: not a JSON object (each line holds one object with "
                                       f"a {text_field!r} field)")
                value = record.get(text_field)
                if not isinstance(value, str):
                    raise DatasetError(f"{file}:{line_no}: missing string field {text_field!r}")
                source = f"{file}#L{line_no}"
                meta = {k: v for k, v in record.items() if k != text_field}
                yield Document(str(record.get("id") or _doc_id(source, value)), value, source, meta)


_BREAKS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


def chunk_text(text: str, *, max_chars: int = 800, overlap: int = 100) -> list[tuple[int, int]]:
    """Split ``text`` into ``(start, end)`` spans of at most ``max_chars``.

    Prefers paragraph, line, sentence and word boundaries; consecutive chunks overlap by
    up to ``overlap`` characters so facts on a boundary stay retrievable.
    """
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("need max_chars >= 1 and 0 <= overlap < max_chars")
    spans: list[tuple[int, int]] = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            window = text[start:end]
            for sep in _BREAKS:
                cut = window.rfind(sep)
                if cut > max_chars // 2:
                    end = start + cut + len(sep)
                    break
        if text[start:end].strip():
            spans.append((start, end))
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        if overlap:  # start the overlap on a word boundary, not mid-word
            gap = re.search(r"\s", text[next_start:end])
            if gap is not None:
                next_start += gap.end()
        start = next_start
    return spans


def chunk_documents(documents: Iterable[Document], *, max_chars: int = 800, overlap: int = 100) -> list[Chunk]:
    chunks = []
    for doc in documents:
        for i, (start, end) in enumerate(chunk_text(doc.text, max_chars=max_chars, overlap=overlap)):
            chunks.append(Chunk(f"{doc.doc_id}:{i}", doc.doc_id, doc.text[start:end], doc.source, start, end, dict(doc.metadata)))
    return chunks
