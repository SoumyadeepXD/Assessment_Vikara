"""
retrieval/reranker.py — Hybrid BM25 + Vector Reranking

Responsibility:
    After the initial vector search returns top-K chunks, this module applies
    a hybrid reranking strategy that combines:
      - Vector similarity scores (from ChromaDB cosine distance)
      - BM25 lexical scores (keyword overlap, TF-IDF-style)
    
    The final ranking is a weighted linear combination of both scores.
    BM25 helps recover high-precision matches that may have lower vector
    similarity (e.g., exact error codes, specific KB article IDs mentioned
    by the user).

    This module is optional — agents call it when result quality needs boosting,
    particularly for technical queries with specific terminology.
"""

import math
import re
import string
from collections import Counter
from typing import Any

import structlog

from retrieval.vector_store import RetrievedChunk

log: structlog.BoundLogger = structlog.get_logger().bind(module="reranker")

# Weighting: final_score = α * vector_score + (1-α) * bm25_score
_DEFAULT_VECTOR_WEIGHT = 0.65
_DEFAULT_BM25_WEIGHT = 0.35

# BM25 hyperparameters (Robertson et al. standard values)
_BM25_K1 = 1.5  # term frequency saturation
_BM25_B = 0.75  # length normalization factor


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "as", "is", "was", "are",
        "were", "be", "been", "being", "have", "has", "had", "do", "does",
        "did", "will", "would", "could", "should", "may", "might", "can",
        "it", "its", "this", "that", "these", "those", "i", "you", "we",
        "they", "he", "she", "what", "how", "when", "where", "which", "who",
    }
)


def _tokenize(text: str) -> list[str]:
    """
    Lowercase, remove punctuation, split on whitespace, remove stopwords.
    Returns a list of meaningful tokens.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [t for t in tokens if t and t not in _STOPWORDS and len(t) > 1]


# ---------------------------------------------------------------------------
# BM25 implementation
# ---------------------------------------------------------------------------


class BM25Scorer:
    """
    Lightweight BM25 scorer over a fixed corpus of document strings.

    Corpus is built from the chunk texts at reranking time (small N, fast).
    """

    def __init__(self, documents: list[str], k1: float = _BM25_K1, b: float = _BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(documents)

        # Tokenize all documents
        self.tokenized_docs: list[list[str]] = [_tokenize(doc) for doc in documents]
        self.doc_lengths: list[int] = [len(doc) for doc in self.tokenized_docs]
        self.avg_doc_length: float = (
            sum(self.doc_lengths) / self.corpus_size if self.corpus_size > 0 else 1.0
        )

        # Build inverted index: term → {doc_index → term_freq}
        self.inverted_index: dict[str, dict[int, int]] = {}
        for doc_idx, tokens in enumerate(self.tokenized_docs):
            term_freq = Counter(tokens)
            for term, freq in term_freq.items():
                if term not in self.inverted_index:
                    self.inverted_index[term] = {}
                self.inverted_index[term][doc_idx] = freq

    def _idf(self, term: str) -> float:
        """Inverse document frequency with smoothing."""
        df = len(self.inverted_index.get(term, {}))
        if df == 0:
            return 0.0
        return math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)

    def score(self, query: str, doc_index: int) -> float:
        """
        Compute BM25 score for a single query against a single document.

        Args:
            query: The search query.
            doc_index: Index of the document in the corpus.

        Returns:
            BM25 score (higher is better). Returns 0.0 for no token overlap.
        """
        query_tokens = _tokenize(query)
        if not query_tokens or doc_index >= self.corpus_size:
            return 0.0

        doc_len = self.doc_lengths[doc_index]
        score = 0.0

        for term in query_tokens:
            if term not in self.inverted_index:
                continue
            tf = self.inverted_index[term].get(doc_index, 0)
            if tf == 0:
                continue

            idf = self._idf(term)
            # BM25 term score formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_length))
            score += idf * (numerator / denominator)

        return score

    def score_all(self, query: str) -> list[float]:
        """Return BM25 scores for all documents in the corpus."""
        return [self.score(query, i) for i in range(self.corpus_size)]


# ---------------------------------------------------------------------------
# Hybrid reranker
# ---------------------------------------------------------------------------


def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    vector_weight: float = _DEFAULT_VECTOR_WEIGHT,
    bm25_weight: float = _DEFAULT_BM25_WEIGHT,
    trace_id: str = "",
) -> list[RetrievedChunk]:
    """
    Rerank retrieved chunks using a hybrid BM25 + vector scoring strategy.

    Args:
        query: The (possibly rewritten) search query.
        chunks: Initial list of chunks from vector search, already scored.
        vector_weight: Weight for the vector similarity component (default 0.65).
        bm25_weight: Weight for the BM25 lexical component (default 0.35).
        trace_id: For correlated logging.

    Returns:
        Reranked list of RetrievedChunk objects (same objects, new order).
        Similarity scores are updated to reflect the hybrid score.
    """
    if not chunks:
        return []

    if len(chunks) == 1:
        return chunks  # no reranking needed for a single result

    texts = [c.text for c in chunks]
    bm25 = BM25Scorer(texts)
    raw_bm25_scores = bm25.score_all(query)

    # Normalize BM25 scores to [0, 1] range for fair combination with vector scores
    max_bm25 = max(raw_bm25_scores) if max(raw_bm25_scores) > 0 else 1.0
    normalized_bm25 = [s / max_bm25 for s in raw_bm25_scores]

    scored: list[tuple[float, int, RetrievedChunk]] = []
    for i, chunk in enumerate(chunks):
        hybrid_score = (
            vector_weight * chunk.similarity_score
            + bm25_weight * normalized_bm25[i]
        )
        scored.append((hybrid_score, i, chunk))

    # Sort by hybrid score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    reranked: list[RetrievedChunk] = []
    for hybrid_score, original_idx, chunk in scored:
        # Create a new chunk with the updated hybrid similarity score
        updated = chunk.model_copy(update={"similarity_score": round(hybrid_score, 4)})
        reranked.append(updated)

    log.info(
        "reranking_complete",
        trace_id=trace_id,
        query_preview=query[:80],
        num_chunks=len(reranked),
        top_score=round(scored[0][0], 4) if scored else 0.0,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
    )

    return reranked


def rerank_and_filter(
    query: str,
    chunks: list[RetrievedChunk],
    similarity_threshold: float,
    vector_weight: float = _DEFAULT_VECTOR_WEIGHT,
    bm25_weight: float = _DEFAULT_BM25_WEIGHT,
    trace_id: str = "",
) -> list[RetrievedChunk]:
    """
    Rerank and then filter chunks below the similarity threshold.

    Convenience wrapper combining rerank() and threshold filtering.
    Used by agents that want fully processed, ready-to-use results.
    """
    reranked = rerank(
        query=query,
        chunks=chunks,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        trace_id=trace_id,
    )
    filtered = [c for c in reranked if c.similarity_score >= similarity_threshold]

    log.info(
        "rerank_filter_complete",
        trace_id=trace_id,
        before_filter=len(reranked),
        after_filter=len(filtered),
        threshold=similarity_threshold,
    )

    return filtered
