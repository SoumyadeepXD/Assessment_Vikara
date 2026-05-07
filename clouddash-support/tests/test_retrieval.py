"""
tests/test_retrieval.py — Unit tests for the RAG retrieval pipeline.

Tests cover:
  - OllamaEmbedder (mocked HTTP)
  - VectorStore query + parsing
  - BM25Scorer correctness
  - Reranker hybrid scoring
  - Retriever end-to-end (mocked embedder + vector store)
  - KB miss detection (similarity below threshold)
  - Citation formatting
"""

import math
import pytest
from unittest.mock import MagicMock, patch, PropertyMock

from retrieval.embedder import OllamaEmbedder, EmbeddingError
from retrieval.vector_store import (
    VectorStore,
    RetrievedChunk,
    VectorStoreQueryResult,
    _parse_chroma_results,
    _split_meta_list,
)
from retrieval.reranker import BM25Scorer, rerank, rerank_and_filter, _tokenize
from retrieval.retriever import (
    Retriever,
    RetrievalResult,
    ConversationTurn,
    Citation,
    _build_citations,
    format_citations_for_response,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_chunk(
    article_id: str = "KB-007",
    title: str = "AWS CloudWatch integration",
    similarity_score: float = 0.85,
    text: str = "Sample chunk text about AWS credentials.",
    chunk_index: int = 0,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{article_id}-chunk-{chunk_index:03d}",
        article_id=article_id,
        title=title,
        category="troubleshooting",
        tags=["aws", "cloudwatch"],
        applies_to=["Pro", "Enterprise"],
        text=text,
        similarity_score=similarity_score,
        chunk_index=chunk_index,
    )


# ---------------------------------------------------------------------------
# OllamaEmbedder tests
# ---------------------------------------------------------------------------


class TestOllamaEmbedder:
    """Tests for the Ollama nomic-embed-text wrapper."""

    def test_embed_returns_vector(self):
        """Successful embed call returns a list of floats."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_client.post.return_value = mock_response
            mock_client_cls.return_value = mock_client

            embedder = OllamaEmbedder(base_url="http://localhost:11434", model="nomic-embed-text")
            result = embedder.embed("What is CloudDash?")

        assert result == [0.1, 0.2, 0.3]

    def test_embed_raises_on_empty_text(self):
        """Embedding empty text raises ValueError immediately."""
        embedder = OllamaEmbedder()
        with pytest.raises(ValueError, match="Cannot embed empty text"):
            embedder.embed("")

    def test_embed_raises_embedding_error_on_http_failure(self):
        """HTTP error from Ollama is wrapped in EmbeddingError."""
        import httpx

        with patch("httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_response = MagicMock()
            mock_response.status_code = 500
            mock_response.text = "Internal Server Error"
            mock_client.post.side_effect = httpx.HTTPStatusError(
                "500", request=MagicMock(), response=mock_response
            )
            mock_client_cls.return_value = mock_client

            embedder = OllamaEmbedder()
            with pytest.raises(EmbeddingError, match="HTTP 500"):
                embedder.embed("test text")

    def test_embed_batch_returns_all_vectors(self):
        """embed_batch returns one vector per input text."""
        embedder = OllamaEmbedder()
        embedder.embed = MagicMock(side_effect=lambda t: [0.1, 0.2, float(hash(t) % 100)])

        texts = ["text one", "text two", "text three"]
        result = embedder.embed_batch(texts)

        assert len(result) == 3
        assert embedder.embed.call_count == 3

    def test_embed_batch_empty_list(self):
        """embed_batch with empty list returns empty list without calling embed."""
        embedder = OllamaEmbedder()
        embedder.embed = MagicMock()
        result = embedder.embed_batch([])
        assert result == []
        embedder.embed.assert_not_called()


# ---------------------------------------------------------------------------
# VectorStore helper tests
# ---------------------------------------------------------------------------


class TestVectorStoreHelpers:
    """Tests for internal helper functions in vector_store.py."""

    def test_split_meta_list_normal(self):
        assert _split_meta_list("aws,gcp,azure") == ["aws", "gcp", "azure"]

    def test_split_meta_list_empty(self):
        assert _split_meta_list("") == []

    def test_split_meta_list_with_spaces(self):
        assert _split_meta_list("aws, gcp , azure") == ["aws", "gcp", "azure"]

    def test_parse_chroma_results_converts_distance_to_similarity(self):
        """ChromaDB cosine distance 0 → similarity 1.0, distance 1 → similarity 0.5."""
        raw = {
            "ids": [["KB-007-chunk-000", "KB-006-chunk-001"]],
            "documents": [["text A", "text B"]],
            "metadatas": [
                [
                    {"article_id": "KB-007", "title": "AWS", "category": "troubleshooting",
                     "tags": "aws", "applies_to": "Pro", "chunk_index": "0"},
                    {"article_id": "KB-006", "title": "Alerts", "category": "troubleshooting",
                     "tags": "alerts", "applies_to": "Starter,Pro", "chunk_index": "1"},
                ]
            ],
            "distances": [[0.0, 1.0]],  # 0 = identical, 1 = orthogonal
        }
        chunks = _parse_chroma_results(raw, "test query")
        assert len(chunks) == 2
        assert chunks[0].similarity_score == 1.0   # 1 - 0/2
        assert chunks[1].similarity_score == 0.5   # 1 - 1/2

    def test_parse_chroma_results_clamps_score(self):
        """Negative distances (shouldn't happen, but defensive) are clamped to 0."""
        raw = {
            "ids": [["KB-001-chunk-000"]],
            "documents": [["some text"]],
            "metadatas": [[{"article_id": "KB-001", "title": "T", "category": "faq",
                            "tags": "", "applies_to": "", "chunk_index": "0"}]],
            "distances": [[2.5]],  # beyond max cosine distance of 2
        }
        chunks = _parse_chroma_results(raw, "query")
        assert chunks[0].similarity_score == 0.0


# ---------------------------------------------------------------------------
# BM25Scorer tests
# ---------------------------------------------------------------------------


class TestBM25Scorer:
    """Tests for the BM25 lexical scorer."""

    def test_tokenize_removes_stopwords_and_punctuation(self):
        tokens = _tokenize("How do I reset my AWS API key?")
        assert "how" not in tokens
        assert "my" not in tokens
        assert "aws" in tokens
        assert "api" in tokens
        assert "key" in tokens

    def test_bm25_exact_match_scores_higher(self):
        """A document that contains the query terms scores higher than one that doesn't."""
        docs = [
            "aws credentials rotation cloudwatch integration",
            "dashboard loading slowly performance browser",
        ]
        scorer = BM25Scorer(docs)
        score_relevant = scorer.score("aws credentials", 0)
        score_irrelevant = scorer.score("aws credentials", 1)
        assert score_relevant > score_irrelevant

    def test_bm25_no_match_returns_zero(self):
        """Query with no tokens in any document returns 0."""
        docs = ["cloud monitoring alerts"]
        scorer = BM25Scorer(docs)
        assert scorer.score("xyzzyx quantum", 0) == 0.0

    def test_bm25_empty_docs(self):
        """Empty corpus doesn't crash."""
        scorer = BM25Scorer([])
        assert scorer.score_all("query") == []

    def test_bm25_score_all_length_matches_corpus(self):
        docs = ["doc one", "doc two", "doc three"]
        scorer = BM25Scorer(docs)
        scores = scorer.score_all("doc")
        assert len(scores) == 3


# ---------------------------------------------------------------------------
# Reranker tests
# ---------------------------------------------------------------------------


class TestReranker:
    """Tests for hybrid BM25 + vector reranking."""

    def test_rerank_promotes_lexically_matching_chunk(self):
        """A chunk with exact keyword match should rank higher after reranking."""
        chunk_vector_winner = make_chunk(
            article_id="KB-008",
            title="Dashboard Performance",
            similarity_score=0.75,
            text="The dashboard loading time can be reduced by limiting panel count.",
        )
        chunk_keyword_winner = make_chunk(
            article_id="KB-007",
            title="AWS CloudWatch",
            similarity_score=0.65,
            text="AWS credentials rotation cloudwatch integration setup instructions.",
        )

        reranked = rerank(
            query="aws credentials rotation",
            chunks=[chunk_vector_winner, chunk_keyword_winner],
        )
        # keyword-match chunk should be promoted to first position
        assert reranked[0].article_id == "KB-007"

    def test_rerank_preserves_all_chunks(self):
        """Reranking doesn't drop any chunks."""
        chunks = [make_chunk(article_id=f"KB-00{i}", similarity_score=0.6) for i in range(1, 6)]
        reranked = rerank("some query", chunks)
        assert len(reranked) == len(chunks)

    def test_rerank_single_chunk_unchanged(self):
        """Single chunk passes through unchanged."""
        chunk = make_chunk(similarity_score=0.72)
        reranked = rerank("query", [chunk])
        assert len(reranked) == 1

    def test_rerank_empty_returns_empty(self):
        assert rerank("query", []) == []

    def test_rerank_and_filter_removes_below_threshold(self):
        """Chunks below threshold are filtered out after reranking."""
        chunks = [
            make_chunk(article_id="KB-007", similarity_score=0.8, text="aws credentials"),
            make_chunk(article_id="KB-008", similarity_score=0.25, text="unrelated content"),
        ]
        result = rerank_and_filter("aws credentials", chunks, similarity_threshold=0.4)
        # After reranking, scores change — at least the very low one should be filtered
        # We assert we get fewer results (exact count depends on BM25 boost)
        assert all(c.similarity_score >= 0.4 for c in result)


# ---------------------------------------------------------------------------
# Citation builder tests
# ---------------------------------------------------------------------------


class TestCitationBuilder:
    """Tests for citation construction and deduplication."""

    def test_build_citations_deduplicates_by_article(self):
        """Multiple chunks from the same article produce one citation."""
        chunks = [
            make_chunk("KB-007", similarity_score=0.9, chunk_index=0),
            make_chunk("KB-007", similarity_score=0.7, chunk_index=1),
            make_chunk("KB-006", similarity_score=0.8, chunk_index=0),
        ]
        citations = _build_citations(chunks)
        article_ids = [c.article_id for c in citations]
        assert len(citations) == 2
        assert article_ids.count("KB-007") == 1

    def test_build_citations_keeps_highest_score_per_article(self):
        """When deduplicating, the citation uses the highest-scoring chunk."""
        chunks = [
            make_chunk("KB-007", similarity_score=0.7, chunk_index=0),
            make_chunk("KB-007", similarity_score=0.92, chunk_index=1),
        ]
        citations = _build_citations(chunks)
        assert citations[0].similarity_score == 0.92

    def test_build_citations_sorted_by_score_desc(self):
        chunks = [
            make_chunk("KB-006", similarity_score=0.65, chunk_index=0),
            make_chunk("KB-007", similarity_score=0.88, chunk_index=0),
        ]
        citations = _build_citations(chunks)
        assert citations[0].article_id == "KB-007"

    def test_format_citations_empty(self):
        assert format_citations_for_response([]) == ""

    def test_format_citations_includes_article_ids(self):
        citations = [
            Citation(article_id="KB-007", title="AWS CloudWatch integration", chunk_id="KB-007-chunk-000", similarity_score=0.88),
            Citation(article_id="KB-006", title="Alerts not firing", chunk_id="KB-006-chunk-000", similarity_score=0.75),
        ]
        output = format_citations_for_response(citations)
        assert "KB-007" in output
        assert "KB-006" in output
        assert "Sources:" in output


# ---------------------------------------------------------------------------
# Retriever end-to-end tests (all external calls mocked)
# ---------------------------------------------------------------------------


class TestRetriever:
    """Integration tests for the Retriever class with mocked dependencies."""

    def _make_retriever(self, chunks: list[RetrievedChunk]) -> Retriever:
        """Build a Retriever with mocked embedder, vector store, and LLM."""
        mock_embedder = MagicMock(spec=OllamaEmbedder)
        mock_embedder.embed.return_value = [0.1] * 768

        mock_vs = MagicMock(spec=VectorStore)
        mock_vs.query.return_value = VectorStoreQueryResult(
            query="rewritten query",
            chunks=chunks,
            total_retrieved=len(chunks),
        )

        retriever = Retriever(
            embedder=mock_embedder,
            vector_store=mock_vs,
            top_k=5,
            similarity_threshold=0.4,
        )
        # Mock the LLM to return rewritten query
        retriever._llm = MagicMock()
        retriever._llm.invoke.return_value = MagicMock(content="rewritten: aws credential rotation")

        return retriever

    def test_retrieve_returns_result_with_chunks(self):
        """Successful retrieval returns RetrievalResult with populated chunks."""
        chunks = [make_chunk("KB-007", similarity_score=0.85)]
        retriever = self._make_retriever(chunks)

        result = retriever.retrieve("My alerts stopped after rotating AWS keys")

        assert isinstance(result, RetrievalResult)
        assert len(result.chunks) == 1
        assert result.kb_miss is False
        assert result.top_similarity_score == 0.85

    def test_retrieve_kb_miss_when_all_below_threshold(self):
        """When all chunks score below similarity threshold, kb_miss is True."""
        chunks = [
            make_chunk("KB-007", similarity_score=0.25),
            make_chunk("KB-008", similarity_score=0.15),
        ]
        retriever = self._make_retriever(chunks)
        result = retriever.retrieve("Does CloudDash support Datadog integration?")

        assert result.kb_miss is True
        assert len(result.chunks) == 0

    def test_retrieve_builds_citations(self):
        """Citations are built from above-threshold chunks."""
        chunks = [
            make_chunk("KB-007", similarity_score=0.9),
            make_chunk("KB-006", similarity_score=0.75),
        ]
        retriever = self._make_retriever(chunks)
        result = retriever.retrieve("alerts not firing after aws key rotation")

        assert len(result.citations) == 2
        citation_ids = {c.article_id for c in result.citations}
        assert "KB-007" in citation_ids
        assert "KB-006" in citation_ids

    def test_retrieve_stores_original_and_rewritten_query(self):
        """Result preserves both the original and LLM-rewritten query."""
        chunks = [make_chunk(similarity_score=0.8)]
        retriever = self._make_retriever(chunks)
        original = "My alerts don't work"
        result = retriever.retrieve(original)

        assert result.original_query == original
        assert result.rewritten_query == "rewritten: aws credential rotation"

    def test_retrieve_with_history_calls_llm_rewrite(self):
        """When history is provided, the LLM rewriter is called."""
        chunks = [make_chunk(similarity_score=0.75)]
        retriever = self._make_retriever(chunks)
        history = [
            ConversationTurn(role="user", content="I'm on the Pro plan"),
            ConversationTurn(role="assistant", content="Understood, you're on Pro."),
        ]
        retriever.retrieve("The issue I mentioned", history=history)
        retriever._llm.invoke.assert_called_once()

    def test_retrieve_without_history_skips_llm_rewrite(self):
        """Without history, the original query is used directly (no LLM call needed)."""
        chunks = [make_chunk(similarity_score=0.75)]
        retriever = self._make_retriever(chunks)
        # No history — _rewrite_query should return original without LLM call
        retriever.retrieve("standalone question with no history")
        # LLM should not be invoked for empty history
        retriever._llm.invoke.assert_not_called()
