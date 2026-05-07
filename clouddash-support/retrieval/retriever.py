"""
retrieval/retriever.py — Query Rewriting + Vector Search + Citation

Responsibility:
    Given a user query and recent conversation history, this module:
      1. Rewrites the query using the last 3 turns of history for better recall
         (e.g., resolves pronoun references, expands abbreviations).
      2. Embeds the rewritten query via OllamaEmbedder.
      3. Queries ChromaDB via VectorStore for top-K chunks.
      4. Filters chunks below the similarity threshold (KB miss detection).
      5. Returns a typed RetrievalResult with citations ready for agent use.
    Query rewriting uses Gemini (via LangChain) to stay consistent with the
    agent reasoning layer.
"""

import os
import uuid
from typing import Literal

import structlog
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from retrieval.embedder import OllamaEmbedder, EmbeddingError
from retrieval.vector_store import VectorStore, RetrievedChunk, VectorStoreError

log: structlog.BoundLogger = structlog.get_logger().bind(module="retriever")

_DEFAULT_TOP_K = int(os.getenv("MAX_RETRIEVAL_RESULTS", "5"))
_DEFAULT_SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.4"))
_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
_HISTORY_WINDOW = 3  # number of past turns to use for query rewriting


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class ConversationTurn(BaseModel):
    """A single turn in conversation history used for query rewriting."""

    role: Literal["user", "assistant"]
    content: str


class Citation(BaseModel):
    """Source citation to be appended to every agent response."""

    article_id: str = Field(..., description="e.g. KB-007")
    title: str = Field(..., description="Full article title")
    chunk_id: str = Field(..., description="Specific chunk ID")
    similarity_score: float

    def format(self) -> str:
        """Return a human-readable citation string."""
        return f"Source: [{self.article_id}] — {self.title}"


class RetrievalResult(BaseModel):
    """Full result of a retrieval operation, ready for agent consumption."""

    original_query: str
    rewritten_query: str
    chunks: list[RetrievedChunk]
    citations: list[Citation]
    kb_miss: bool = Field(
        default=False,
        description="True when all chunks are below similarity threshold — no relevant content found.",
    )
    top_similarity_score: float = Field(default=0.0)


# ---------------------------------------------------------------------------
# Query rewriter
# ---------------------------------------------------------------------------

_REWRITE_SYSTEM_PROMPT = (
    "You are a query rewriting assistant for a cloud infrastructure support knowledge base. "
    "Given the last few turns of conversation and the user's latest message, produce a single, "
    "self-contained search query that captures the user's true intent. "
    "Resolve pronouns ('it', 'that issue', 'the integration'), expand abbreviations, and include "
    "relevant context from history (e.g., cloud provider, plan type, specific error). "
    "Output ONLY the rewritten query — no explanation, no preamble."
)


def _rewrite_query(
    query: str,
    history: list[ConversationTurn],
    llm: ChatGoogleGenerativeAI,
    trace_id: str,
) -> str:
    """
    Use Gemini to rewrite the query with conversation context.

    Falls back to the original query if rewriting fails.
    """
    if not history:
        return query

    recent = history[-_HISTORY_WINDOW:]
    history_text = "\n".join(
        f"{turn.role.upper()}: {turn.content}" for turn in recent
    )
    user_message = (
        f"Conversation history:\n{history_text}\n\n"
        f"Latest user message: {query}\n\n"
        "Rewritten search query:"
    )

    try:
        response = llm.invoke(
            [
                SystemMessage(content=_REWRITE_SYSTEM_PROMPT),
                HumanMessage(content=user_message),
            ]
        )
        rewritten = response.content.strip()
        log.info(
            "query_rewritten",
            trace_id=trace_id,
            original=query,
            rewritten=rewritten,
        )
        return rewritten
    except Exception as exc:
        log.warning(
            "query_rewrite_failed_using_original",
            trace_id=trace_id,
            error=str(exc),
            original=query,
        )
        return query  # graceful degradation


# ---------------------------------------------------------------------------
# Main Retriever class
# ---------------------------------------------------------------------------


class Retriever:
    """
    Orchestrates query rewriting → embedding → vector search → citation.

    This is the primary entry point used by all specialist agents.
    """

    def __init__(
        self,
        embedder: OllamaEmbedder | None = None,
        vector_store: VectorStore | None = None,
        top_k: int = _DEFAULT_TOP_K,
        similarity_threshold: float = _DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.embedder = embedder or OllamaEmbedder()
        self.vector_store = vector_store or VectorStore()
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        self._llm = ChatGoogleGenerativeAI(
            model=_GEMINI_MODEL,
            temperature=0.0,  # deterministic rewrites
            google_api_key=os.getenv("GEMINI_API_KEY"),
        )

        log.info(
            "retriever_initialized",
            top_k=self.top_k,
            similarity_threshold=self.similarity_threshold,
            model=_GEMINI_MODEL,
        )

    def retrieve(
        self,
        query: str,
        history: list[ConversationTurn] | None = None,
        trace_id: str | None = None,
        category_filter: str | None = None,
    ) -> RetrievalResult:
        """
        Full retrieval pipeline: rewrite → embed → search → filter → cite.

        Args:
            query: The user's current message.
            history: Recent conversation turns for context-aware rewriting.
            trace_id: Trace ID for correlated logging (generated if not provided).
            category_filter: Optional ChromaDB metadata filter by article category.

        Returns:
            RetrievalResult with typed chunks, citations, and kb_miss flag.

        Raises:
            EmbeddingError: If Ollama embedding fails.
            VectorStoreError: If ChromaDB query fails.
        """
        trace_id = trace_id or str(uuid.uuid4())
        history = history or []

        log.info(
            "retrieval_started",
            trace_id=trace_id,
            query_preview=query[:100],
            history_turns=len(history),
        )

        # Step 1: Rewrite query with conversation context
        rewritten_query = _rewrite_query(query, history, self._llm, trace_id)

        # Step 2: Embed the rewritten query
        try:
            query_embedding = self.embedder.embed(rewritten_query)
        except EmbeddingError as exc:
            log.error("retrieval_embedding_failed", trace_id=trace_id, error=str(exc))
            raise

        # Step 3: Vector search in ChromaDB
        where_filter = {"category": category_filter} if category_filter else None
        try:
            query_result = self.vector_store.query(
                query_embedding=query_embedding,
                query_text=rewritten_query,
                top_k=self.top_k,
                where=where_filter,
            )
        except VectorStoreError as exc:
            log.error("retrieval_vector_search_failed", trace_id=trace_id, error=str(exc))
            raise

        all_chunks = query_result.chunks

        # Step 4: Filter by similarity threshold
        above_threshold = [
            c for c in all_chunks if c.similarity_score >= self.similarity_threshold
        ]

        kb_miss = len(above_threshold) == 0
        top_score = max((c.similarity_score for c in all_chunks), default=0.0)

        log.info(
            "retrieval_complete",
            trace_id=trace_id,
            total_retrieved=len(all_chunks),
            above_threshold=len(above_threshold),
            top_similarity=round(top_score, 4),
            kb_miss=kb_miss,
            threshold=self.similarity_threshold,
        )

        # Step 5: Build citations (deduplicated per article)
        citations = _build_citations(above_threshold)

        return RetrievalResult(
            original_query=query,
            rewritten_query=rewritten_query,
            chunks=above_threshold,
            citations=citations,
            kb_miss=kb_miss,
            top_similarity_score=round(top_score, 4),
        )

    def retrieve_by_article(self, article_id: str) -> list[RetrievedChunk]:
        """
        Directly fetch all chunks for a specific KB article by ID.
        Used when an agent needs to reference a specific article without vector search.
        """
        return self.vector_store.get_by_article_id(article_id)


# ---------------------------------------------------------------------------
# Citation helpers
# ---------------------------------------------------------------------------


def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """
    Build deduplicated citations from retrieved chunks.
    One citation per unique article_id, using the highest-scoring chunk.
    """
    seen: dict[str, Citation] = {}
    for chunk in chunks:
        if chunk.article_id not in seen or chunk.similarity_score > seen[chunk.article_id].similarity_score:
            seen[chunk.article_id] = Citation(
                article_id=chunk.article_id,
                title=chunk.title,
                chunk_id=chunk.chunk_id,
                similarity_score=chunk.similarity_score,
            )

    # Sort by similarity score descending
    return sorted(seen.values(), key=lambda c: c.similarity_score, reverse=True)


def format_citations_for_response(citations: list[Citation]) -> str:
    """
    Format a list of citations into a string block for agent responses.

    Example output:
        Sources:
        • [KB-007] — AWS CloudWatch integration setup and credential rotation
        • [KB-006] — Alerts not firing — diagnosis and fix
    """
    if not citations:
        return ""
    lines = ["**Sources:**"]
    for c in citations:
        lines.append(f"• {c.format()}")
    return "\n".join(lines)
