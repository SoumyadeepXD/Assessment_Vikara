"""
retrieval/vector_store.py — ChromaDB Read/Write Interface

Responsibility:
    Provide a clean, typed interface for querying and managing the ChromaDB
    vector store. Encapsulates all ChromaDB calls so the rest of the codebase
    interacts with typed Pydantic models, not raw ChromaDB dicts.
    The collection is opened read-only at query time (already populated by ingest.py).
"""

import os
from typing import Any

import structlog
from chromadb import PersistentClient
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, Field

log: structlog.BoundLogger = structlog.get_logger().bind(module="vector_store")

_DEFAULT_CHROMA_PATH = "./chroma_db"
_DEFAULT_COLLECTION = "clouddash_kb"


# ---------------------------------------------------------------------------
# Pydantic models for typed retrieval results
# ---------------------------------------------------------------------------


class RetrievedChunk(BaseModel):
    """A single chunk returned from the vector store query."""

    chunk_id: str = Field(..., description="Unique chunk ID, e.g. KB-007-chunk-002")
    article_id: str = Field(..., description="Source article ID, e.g. KB-007")
    title: str = Field(..., description="Article title")
    category: str = Field(..., description="Article category: faq|troubleshooting|billing|api|account")
    tags: list[str] = Field(default_factory=list, description="Article tags")
    applies_to: list[str] = Field(default_factory=list, description="Applicable plans")
    text: str = Field(..., description="The chunk text content")
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Cosine similarity score (1=identical)")
    chunk_index: int = Field(default=0, description="Position of this chunk within the article")


class VectorStoreQueryResult(BaseModel):
    """Container for all chunks returned from a single query."""

    query: str
    chunks: list[RetrievedChunk]
    total_retrieved: int


# ---------------------------------------------------------------------------
# VectorStore class
# ---------------------------------------------------------------------------


class VectorStore:
    """
    Read/write interface for the ChromaDB knowledge base collection.

    The collection must already be populated by knowledge_base/ingest.py.
    This class is safe to instantiate multiple times — ChromaDB's PersistentClient
    handles concurrent reads correctly.
    """

    def __init__(
        self,
        persist_path: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.persist_path: str = persist_path or os.getenv(
            "CHROMA_PERSIST_PATH", _DEFAULT_CHROMA_PATH
        )
        self.collection_name: str = collection_name or os.getenv(
            "CHROMA_COLLECTION_NAME", _DEFAULT_COLLECTION
        )

        self._client = PersistentClient(
            path=self.persist_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        log.info(
            "vector_store_initialized",
            persist_path=self.persist_path,
            collection=self.collection_name,
            count=self._collection.count(),
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> VectorStoreQueryResult:
        """
        Perform a vector similarity search against the collection.

        Args:
            query_embedding: Pre-computed embedding of the query text.
            query_text: The original query (stored for context in results).
            top_k: Number of top results to return.
            where: Optional ChromaDB metadata filter dict, e.g. {"category": "billing"}.

        Returns:
            VectorStoreQueryResult with typed RetrievedChunk objects.

        Raises:
            VectorStoreError: If the ChromaDB query fails.
        """
        try:
            kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": top_k,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where

            raw = self._collection.query(**kwargs)
        except Exception as exc:
            log.error("chroma_query_failed", error=str(exc), query_preview=query_text[:80])
            raise VectorStoreError(f"ChromaDB query failed: {exc}") from exc

        chunks = _parse_chroma_results(raw, query_text)

        log.info(
            "vector_store_query_complete",
            query_preview=query_text[:80],
            top_k=top_k,
            retrieved=len(chunks),
        )

        return VectorStoreQueryResult(
            query=query_text,
            chunks=chunks,
            total_retrieved=len(chunks),
        )

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return total number of chunks in the collection."""
        return self._collection.count()

    def get_by_article_id(self, article_id: str) -> list[RetrievedChunk]:
        """
        Retrieve all chunks belonging to a specific article.

        Useful for fetching an article's full content without a vector query.
        """
        try:
            raw = self._collection.get(
                where={"article_id": article_id},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            log.error("chroma_get_failed", article_id=article_id, error=str(exc))
            raise VectorStoreError(f"ChromaDB get failed: {exc}") from exc

        if not raw["ids"]:
            return []

        chunks: list[RetrievedChunk] = []
        for i, chunk_id in enumerate(raw["ids"]):
            meta = raw["metadatas"][i]
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    article_id=meta.get("article_id", ""),
                    title=meta.get("title", ""),
                    category=meta.get("category", ""),
                    tags=_split_meta_list(meta.get("tags", "")),
                    applies_to=_split_meta_list(meta.get("applies_to", "")),
                    text=raw["documents"][i],
                    similarity_score=1.0,  # direct lookup, not similarity
                    chunk_index=int(meta.get("chunk_index", 0)),
                )
            )

        return sorted(chunks, key=lambda c: c.chunk_index)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_chroma_results(raw: dict[str, Any], query_text: str) -> list[RetrievedChunk]:
    """Convert raw ChromaDB query output into typed RetrievedChunk objects."""
    chunks: list[RetrievedChunk] = []

    ids = raw.get("ids", [[]])[0]
    documents = raw.get("documents", [[]])[0]
    metadatas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    for i, chunk_id in enumerate(ids):
        meta = metadatas[i] if i < len(metadatas) else {}
        text = documents[i] if i < len(documents) else ""
        # ChromaDB cosine distance: 0=identical, 2=opposite → similarity = 1 - distance/2
        distance = distances[i] if i < len(distances) else 1.0
        similarity = max(0.0, min(1.0, 1.0 - (distance / 2.0)))

        chunks.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                article_id=meta.get("article_id", ""),
                title=meta.get("title", ""),
                category=meta.get("category", ""),
                tags=_split_meta_list(meta.get("tags", "")),
                applies_to=_split_meta_list(meta.get("applies_to", "")),
                text=text,
                similarity_score=round(similarity, 4),
                chunk_index=int(meta.get("chunk_index", 0)),
            )
        )

    return chunks


def _split_meta_list(raw: str) -> list[str]:
    """Split a comma-separated metadata string into a list. Empty string → []."""
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


class VectorStoreError(Exception):
    """Raised when a ChromaDB operation fails."""
