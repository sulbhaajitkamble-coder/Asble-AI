"""Local retrieval and retrieval-augmented prompting (no network access, no remote indexes)."""

from foundation_model.retrieval.documents import (
    Chunk,
    Document,
    chunk_documents,
    chunk_text,
    document_files,
    load_documents,
)
from foundation_model.retrieval.index import (
    BM25Index,
    Embedder,
    HashingEmbedder,
    HybridRetriever,
    SearchHit,
    VectorIndex,
    tokenize_for_search,
)
from foundation_model.retrieval.rag import Citation, CitationCheck, RetrievedContext, build_context, verify_citations

__all__ = [
    "BM25Index",
    "Chunk",
    "Citation",
    "CitationCheck",
    "Document",
    "Embedder",
    "HashingEmbedder",
    "HybridRetriever",
    "RetrievedContext",
    "SearchHit",
    "VectorIndex",
    "build_context",
    "chunk_documents",
    "chunk_text",
    "document_files",
    "load_documents",
    "tokenize_for_search",
    "verify_citations",
]
