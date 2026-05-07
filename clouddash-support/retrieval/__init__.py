"""
retrieval/__init__.py

Exports the public retrieval API for convenient importing by agents.
"""

from retrieval.embedder import OllamaEmbedder, EmbeddingError
from retrieval.vector_store import VectorStore, RetrievedChunk, VectorStoreQueryResult, VectorStoreError
from retrieval.retriever import (
    Retriever,
    RetrievalResult,
    ConversationTurn,
    Citation,
    format_citations_for_response,
)
from retrieval.reranker import rerank, rerank_and_filter, BM25Scorer

__all__ = [
    "OllamaEmbedder",
    "EmbeddingError",
    "VectorStore",
    "RetrievedChunk",
    "VectorStoreQueryResult",
    "VectorStoreError",
    "Retriever",
    "RetrievalResult",
    "ConversationTurn",
    "Citation",
    "format_citations_for_response",
    "rerank",
    "rerank_and_filter",
    "BM25Scorer",
]
