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
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Collection, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from foundation_model.retrieval.documents import Chunk, chunk_documents, load_documents
from foundation_model.retrieval.index import BM25Index
from foundation_model.retrieval.rag import RetrievedContext, build_context
from foundation_model.services.paths import Home, PlatformError, as_dict, private_dir, read_json, write_json

__all__ = ["MAX_CHUNKS", "DocumentMemory", "file_of"]

MAX_CHUNKS = 50_000
MIN_ID_PREFIX = 6  # a shorter start of an id could match by chance
_LINE = re.compile(r"#L\d+$")


def file_of(source: str) -> str:
    """The file a document was read from: its source without the ``#L12`` of a JSONL line."""
    return _LINE.sub("", source)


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
        temporary = self.chunks_path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        temporary.chmod(0o600)
        temporary.replace(self.chunks_path)
        write_json(self.index_path, {"documents": documents}, private=True)

    def add(self, paths: list[str], *, max_chars: int = 800) -> list[dict[str, Any]]:
        """Read ``paths`` (files or folders) into memory.  A file added again replaces what was read from
        it before, so an edited file does not leave its older text behind."""
        for raw in paths:
            if not Path(raw).exists():
                raise PlatformError(f"{raw} does not exist")
        # Full paths, so that a file added again from another folder is still the same file.
        loaded = list(load_documents([os.path.abspath(os.path.expanduser(raw)) for raw in paths]))
        if not loaded:
            raise PlatformError("no text, Markdown or JSONL files were found there")
        files = {file_of(doc.source) for doc in loaded}
        replaced = {doc.doc_id for doc in loaded} | {
            d["doc_id"] for d in self.documents() if file_of(str(d.get("source", ""))) in files}
        documents = {d["doc_id"]: d for d in self.documents() if d["doc_id"] not in replaced}
        chunks = [c for c in self._chunks() if c.doc_id not in replaced]
        new_chunks = chunk_documents(loaded, max_chars=max_chars)
        if len(chunks) + len(new_chunks) > MAX_CHUNKS:
            raise PlatformError(f"memory holds at most {MAX_CHUNKS} passages; remove some first")
        added = []
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for doc in loaded:
            count = sum(1 for c in new_chunks if c.doc_id == doc.doc_id)
            entry = {"doc_id": doc.doc_id, "source": doc.source, "chars": len(doc.text), "passages": count,
                     "added_at": now}
            documents[doc.doc_id] = entry
            added.append(entry)
        self._write(list(documents.values()), chunks + new_chunks)
        return added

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
