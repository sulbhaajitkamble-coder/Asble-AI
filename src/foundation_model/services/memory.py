"""Document memory: local files the owner adds, searched with BM25 and quoted with citations.

``asble memory add notes/`` reads text, Markdown and JSONL files (local paths only; nothing is
fetched from the network), splits them into passages and keeps them in ``memory/``.  Searching is
Okapi BM25 over words, so it finds passages that share words with the question; it does not
understand meaning.  ``asble remote ask --memory`` adds the best passages to the question as
reference material the model is told to treat as data, not instructions.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from foundation_model.retrieval.documents import Chunk, chunk_documents, load_documents
from foundation_model.retrieval.index import BM25Index
from foundation_model.retrieval.rag import RetrievedContext, build_context
from foundation_model.services.paths import Home, PlatformError, as_dict, private_dir, read_json, write_json

__all__ = ["MAX_CHUNKS", "DocumentMemory"]

MAX_CHUNKS = 50_000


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
        for raw in paths:
            if not Path(raw).exists():
                raise PlatformError(f"{raw} does not exist")
        loaded = list(load_documents(paths))
        if not loaded:
            raise PlatformError("no text, Markdown or JSONL files were found there")
        documents = {d["doc_id"]: d for d in self.documents()}
        chunks = [c for c in self._chunks() if c.doc_id not in {doc.doc_id for doc in loaded}]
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

    def forget(self, doc_id: str | None = None) -> int:
        """Remove one document (``doc_id``) or, with None, everything.  Returns documents removed."""
        documents = self.documents()
        if doc_id is None:
            removed = len(documents)
            self._write([], [])
            return removed
        kept = [d for d in documents if d.get("doc_id") != doc_id and d.get("source") != doc_id]
        if len(kept) == len(documents):
            raise PlatformError(f"no document {doc_id!r} in memory (asble memory list)")
        gone = {d["doc_id"] for d in documents} - {d["doc_id"] for d in kept}
        self._write(kept, [c for c in self._chunks() if c.doc_id not in gone])
        return len(gone)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        chunks = self._chunks()
        if not chunks:
            return []
        return [hit.to_dict() for hit in BM25Index(chunks).search(query, top_k=top_k)]

    def context(self, query: str, *, top_k: int = 4, max_chars: int = 4000) -> RetrievedContext | None:
        chunks = self._chunks()
        if not chunks:
            return None
        return build_context(query, BM25Index(chunks), top_k=top_k, max_chars=max_chars)
