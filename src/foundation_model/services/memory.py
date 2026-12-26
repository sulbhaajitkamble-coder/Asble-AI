"""Document memory: local files the owner adds, searched with BM25 and quoted with citations.

``asble memory add notes/`` reads text, Markdown and JSONL files (local paths only; nothing is
fetched from the network), splits them into passages and keeps them in ``memory/``.  Searching is
Okapi BM25 over words, so it finds passages that share words with the question; it does not
understand meaning.  ``asble remote ask --memory`` adds the best passages to the question as
reference material the model is told to treat as data, not instructions.

A search can be kept to some documents (:meth:`DocumentMemory.choose`): a conversation that names
its documents uses only those (``asble remote chat --memory-doc notes.md``, ``/memory`` in the chat).
A choice names files, by path or by file name, or single records of a JSONL file by id.  Adding a
file again replaces what was read from it before, so a choice that names the file uses its new text.

Memory notes each file's size and modification time when it reads it.  :meth:`DocumentMemory.refresh`
reads again the files that changed since (the chat and ``asble remote ask`` do so before each
question that takes passages, ``asble memory refresh`` on request), so answers use a file's current
text.  A file is read whole or not at all: one over :data:`MAX_DOCUMENT_BYTES`, or with a line that is
not a JSON object, is refused with the reason, and memory keeps what it had.
"""

from __future__ import annotations

import json
import os
import re
import stat
import time
from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from foundation_model.core.errors import FoundationModelError
from foundation_model.retrieval.documents import (
    MAX_DOCUMENT_BYTES,
    Chunk,
    Document,
    chunk_documents,
    document_files,
    load_documents,
)
from foundation_model.retrieval.index import BM25Index
from foundation_model.retrieval.rag import RetrievedContext, build_context
from foundation_model.services.paths import Home, PlatformError, as_dict, private_dir, read_json, write_json

__all__ = ["MAX_CHUNKS", "MAX_DOCUMENT_BYTES", "DocumentMemory", "file_of", "refresh_notes"]

MAX_CHUNKS = 50_000
MIN_ID_PREFIX = 6  # a shorter start of an id could match by chance
_LINE = re.compile(r"#L\d+$")
_REMOTE = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)


def file_of(source: str) -> str:
    """The file a document was read from: its source without the ``#L12`` of a JSONL line."""
    return _LINE.sub("", source)


def _megabytes(size: int) -> str:
    """``21 MB``, ``20.5 MB``: a size as the limit is written."""
    return f"{size / (1024 * 1024):.1f}".rstrip("0").rstrip(".") + " MB"


def _unreadable(exc: OSError) -> str:
    return f"could not read {exc.filename}: {exc.strerror or exc}" if exc.filename else f"could not read a file: {exc}"


def refresh_notes(report: dict[str, Any]) -> list[str]:
    """One line for each file that a refresh read again or could not read again (for the chat and ``ask``);
    files that are gone are left to ``asble memory refresh``, which lists them."""
    notes = [f"(memory: {Path(file).name} changed, so its new text is used)" for file in report.get("updated", [])]
    notes += [f"(memory: {item['error']}; the text read before is used)" for item in report.get("failed", [])]
    return notes


class DocumentMemory:
    def __init__(self, home: Home) -> None:
        self.directory = home.root / "memory"
        self.chunks_path = self.directory / "chunks.jsonl"
        self.index_path = self.directory / "documents.json"

    def documents(self) -> list[dict[str, Any]]:
        data = as_dict(read_json(self.index_path, {"documents": []})).get("documents")
        return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []

    def _chunks(self) -> list[Chunk]:
        if not self.chunks_path.exists():
            return []
        out = []
        with self.chunks_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    out.append(Chunk(**{k: item[k] for k in Chunk.__dataclass_fields__ if k in item}))
        return out

    def _write(self, documents: list[dict[str, Any]], chunks: list[Chunk]) -> None:
        private_dir(self.directory)
        temporary = self.chunks_path.with_suffix(f".{os.getpid()}.tmp")  # two writers never share one
        with temporary.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        temporary.chmod(0o600)
        temporary.replace(self.chunks_path)
        write_json(self.index_path, {"documents": documents}, private=True)

    def add(self, paths: list[str], *, max_chars: int = 800) -> list[dict[str, Any]]:
        """Read ``paths`` (files or folders) into memory: every file, or nothing when one is refused (over the
        size limit, unreadable, or a JSONL line that is not an object).  A file added again replaces what was
        read from it before, so an edited file does not leave its older text behind."""
        for raw in paths:
            if _REMOTE.match(raw):
                raise PlatformError(f"memory reads files on this computer only, and {raw} is a web address")
            if not Path(raw).expanduser().exists():
                raise PlatformError(f"{raw} does not exist")
        try:  # full paths, so that a file added again from another folder is still the same file
            files = list(document_files([os.path.abspath(os.path.expanduser(raw)) for raw in paths]))
        except OSError as exc:
            raise PlatformError(f"{_unreadable(exc)}; nothing was added") from exc
        if not files:
            raise PlatformError("no text, Markdown or JSONL files were found there")
        try:
            loaded, stats = self._read(files)
        except PlatformError as exc:
            raise PlatformError(f"{exc}; nothing was added") from exc
        return self._store([str(file) for file in files], loaded, stats, max_chars=max_chars)

    @staticmethod
    def _read(files: list[Path]) -> tuple[list[Document], dict[str, tuple[int, int]]]:
        """The documents of ``files`` and each file's size and modification time.  They are taken before the
        file is read, so a change made while it is read shows as a change at the next refresh."""
        stats: dict[str, tuple[int, int]] = {}
        for file in files:
            try:
                info = file.stat()
            except OSError as exc:
                raise PlatformError(_unreadable(exc)) from exc
            if info.st_size > MAX_DOCUMENT_BYTES:
                raise PlatformError(f"{file} is {_megabytes(info.st_size)}, more than the "
                                    f"{_megabytes(MAX_DOCUMENT_BYTES)} memory reads from one file (split it into "
                                    "smaller files)")
            stats[str(file)] = (info.st_size, info.st_mtime_ns)
        try:
            return list(load_documents(files)), stats
        except FoundationModelError as exc:  # an invalid JSONL line, a file that grew past the limit
            raise PlatformError(str(exc)) from exc
        except OSError as exc:
            raise PlatformError(_unreadable(exc)) from exc

    def _store(self, files: list[str], loaded: list[Document], stats: dict[str, tuple[int, int]], *,
               max_chars: int) -> list[dict[str, Any]]:
        """Keep ``loaded`` in place of everything read before from ``files`` (all of them, also a file that holds
        no documents now), in one write.  A file read again keeps the date it was first added."""
        names = set(files)
        current = self.documents()
        first_added: dict[str, str] = {}
        for d in current:
            file = file_of(str(d.get("source", "")))
            if file in names and d.get("added_at"):
                first_added[file] = min(first_added.get(file, str(d["added_at"])), str(d["added_at"]))
        replaced = {doc.doc_id for doc in loaded} | {
            d["doc_id"] for d in current if file_of(str(d.get("source", ""))) in names}
        documents = {d["doc_id"]: d for d in current if d["doc_id"] not in replaced}
        chunks = [c for c in self._chunks() if c.doc_id not in replaced]
        new_chunks = chunk_documents(loaded, max_chars=max_chars)
        if len(chunks) + len(new_chunks) > MAX_CHUNKS:
            raise PlatformError(f"memory holds at most {MAX_CHUNKS:,} passages, and this would make "
                                f"{len(chunks) + len(new_chunks):,}; remove some first (asble memory forget)")
        passages = Counter(chunk.doc_id for chunk in new_chunks)
        added = []
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for doc in loaded:
            file = file_of(doc.source)
            size, modified = stats.get(file, (None, None))
            entry = {"doc_id": doc.doc_id, "source": doc.source, "chars": len(doc.text),
                     "passages": passages[doc.doc_id], "added_at": first_added.get(file, now), "read_at": now,
                     "file_size": size, "file_mtime_ns": modified}
            documents[doc.doc_id] = entry
            added.append(entry)
        self._write(list(documents.values()), chunks + new_chunks)
        return added

    def refresh(self, *, forget_missing: bool = False, max_chars: int = 800) -> dict[str, Any]:
        """Read again every file in memory that changed since it was read (its size or modification time is not
        the one noted then), so searches find its current text.  A file that cannot be read again keeps the
        text read before, and so does a file that is gone, unless ``forget_missing`` removes its documents.
        All changes are written at once.  Returns what was done: ``updated`` and ``missing`` files, the
        number ``unchanged``, ``failed`` files with the reason, and the number of documents ``forgotten``."""
        by_file: dict[str, list[dict[str, Any]]] = {}
        for d in self.documents():
            by_file.setdefault(file_of(str(d.get("source", ""))), []).append(d)
        changed: list[str] = []
        missing: list[str] = []
        failed: list[dict[str, str]] = []
        unchanged = 0
        for file, entries in sorted(by_file.items()):
            try:
                info = os.stat(file)
            except FileNotFoundError:
                missing.append(file)
                continue
            except OSError as exc:
                failed.append({"file": file, "error": _unreadable(exc)})
                continue
            if not stat.S_ISREG(info.st_mode):
                failed.append({"file": file, "error": f"{file} is no longer a file"})
            elif all(e.get("file_size") == info.st_size and e.get("file_mtime_ns") == info.st_mtime_ns
                     for e in entries):
                unchanged += 1
            else:  # also a file added before memory noted sizes and times: read once more, then noted
                changed.append(file)
        loaded: list[Document] = []
        stats: dict[str, tuple[int, int]] = {}
        updated: list[str] = []
        for file in changed:
            try:
                documents, noted = self._read([Path(file)])
            except PlatformError as exc:
                failed.append({"file": file, "error": str(exc)})
                continue
            loaded += documents
            stats.update(noted)
            updated.append(file)
        forgotten = sum(len(by_file[file]) for file in missing) if forget_missing else 0
        replaced = updated + (missing if forget_missing else [])
        if replaced:
            self._store(replaced, loaded, stats, max_chars=max_chars)
        return {"updated": updated, "unchanged": unchanged, "missing": missing, "failed": failed,
                "forgotten": forgotten}

    def forget(self, name: str | None = None) -> int:
        """Remove a file's documents or one document (named as :meth:`choose` takes names) or, with None,
        everything.  Returns the number of documents removed."""
        documents = self.documents()
        if name is None:
            removed = len(documents)
            self._write([], [])
            return removed
        entry = self._resolve(name, documents)
        kept = [d for d in documents if d.get("doc_id") != entry and file_of(str(d.get("source", ""))) != entry]
        gone = {d["doc_id"] for d in documents} - {d["doc_id"] for d in kept}
        self._write(kept, [c for c in self._chunks() if c.doc_id not in gone])
        return len(gone)

    # ------------------------------------------------------------------ choosing documents
    @staticmethod
    def _resolve(name: str, documents: list[dict[str, Any]]) -> str:
        """The one file or document ``name`` names: a file by its path or its file name, a document by its id
        or the start of it (at least six characters).  A text file is one document, so its id names the
        file, which stays right when the file is added again with new text (and a new id)."""
        files = sorted({file_of(str(d.get("source", ""))) for d in documents})
        full = os.path.abspath(os.path.expanduser(name))
        by_file = [f for f in files if f in (name, full)] or [f for f in files if Path(f).name == name]
        by_id = [d for d in documents if d.get("doc_id") == name] or (
            [d for d in documents if str(d.get("doc_id", "")).startswith(name)] if len(name) >= MIN_ID_PREFIX else [])
        matches = list(dict.fromkeys(
            by_file + [str(d["doc_id"]) if _LINE.search(str(d.get("source", ""))) else file_of(str(d.get("source", "")))
                       for d in by_id]))
        if not matches:
            raise PlatformError(f"no document or file {name!r} in memory (asble memory list shows them)")
        if len(matches) > 1:
            raise PlatformError(f"{name!r} names more than one: {', '.join(matches[:5])}; give the full path or the "
                                "id (asble memory list)")
        return matches[0]

    def choose(self, names: Iterable[str]) -> list[str]:
        """The documents ``names`` name, as kept in a choice: files (by path or file name) and single documents
        (by id, or the start of it).  Each name must name exactly one file or document in memory."""
        documents = self.documents()
        chosen: list[str] = []
        for raw in names:
            name = raw.strip()
            if name:
                entry = self._resolve(name, documents)
                if entry not in chosen:
                    chosen.append(entry)
        if not chosen:
            raise PlatformError("name at least one document: a file name, a path or an id (asble memory list)")
        return chosen

    def document_names(self, chosen: Collection[str]) -> tuple[list[str], list[str]]:
        """What a choice names, for the user: the files and documents still in memory, and those that are
        no longer there (forgotten, or a document id whose file was added again since)."""
        documents = self.documents()
        files = {file_of(str(d.get("source", ""))) for d in documents}
        sources = {str(d.get("doc_id")): str(d.get("source", "")) for d in documents}
        present, gone = [], []
        for entry in chosen:
            if entry in files:
                present.append(entry)
            elif entry in sources:
                present.append(f"{entry} ({sources[entry]})")
            else:
                gone.append(entry)
        return present, gone

    def _allowed(self, documents: Collection[str] | None) -> list[Chunk]:
        chunks = self._chunks()
        if documents is None:
            return chunks
        allowed = set(documents)
        return [c for c in chunks if c.doc_id in allowed or file_of(c.source) in allowed]

    def search(self, query: str, top_k: int = 5, *, documents: Collection[str] | None = None) -> list[dict[str, Any]]:
        """The best passages for ``query``, from every document, or only from the chosen ``documents``."""
        chunks = self._allowed(documents)
        if not chunks:
            return []
        return [hit.to_dict() for hit in BM25Index(chunks).search(query, top_k=top_k)]

    def context(self, query: str, *, top_k: int = 4, max_chars: int = 4000,
                documents: Collection[str] | None = None) -> RetrievedContext | None:
        chunks = self._allowed(documents)
        if not chunks:
            return None
        return build_context(query, BM25Index(chunks), top_k=top_k, max_chars=max_chars)
