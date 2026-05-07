"""
ingest.py — Knowledge Base Ingestion Pipeline

Responsibility:
    Load all 20 KB JSON articles from knowledge_base/articles/,
    chunk each article by paragraph (max 400 tokens, 50-token overlap),
    embed chunks with Ollama nomic-embed-text, and persist into ChromaDB.
    Idempotent: skips re-ingestion if articles already exist in the collection.
    Run this script once before starting the API server.
"""

import json
import logging
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import structlog
from chromadb import PersistentClient
from chromadb.config import Settings as ChromaSettings

# Allow running from the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.embedder import OllamaEmbedder

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)
log: structlog.BoundLogger = structlog.get_logger().bind(module="ingest")

# ---------------------------------------------------------------------------
# Constants — pulled from environment / defaults matching settings.yaml
# ---------------------------------------------------------------------------
import os
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

ARTICLES_DIR = Path(__file__).parent / "articles"
CHROMA_PERSIST_PATH = os.getenv("CHROMA_PERSIST_PATH", str(PROJECT_ROOT / "chroma_db"))
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "clouddash_kb")
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "400"))  # tokens (approx 4 chars/token)
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))  # tokens overlap


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _approximate_token_count(text: str) -> int:
    """Rough token estimate: ~4 characters per token (GPT-family heuristic)."""
    return max(1, len(text) // 4)


def chunk_article(article: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Split article content into overlapping paragraph-based chunks.

    Strategy:
      1. Split on double newlines (paragraph boundaries).
      2. Accumulate paragraphs into a chunk until CHUNK_SIZE tokens exceeded.
      3. When limit hit, save chunk and start new chunk retaining last
         CHUNK_OVERLAP tokens worth of text for context continuity.

    Returns:
        List of chunk dicts with text and full metadata for ChromaDB.
    """
    content: str = article["content"]
    paragraphs: list[str] = [p.strip() for p in re.split(r"\n{2,}", content) if p.strip()]

    chunks: list[dict[str, Any]] = []
    current_paragraphs: list[str] = []
    current_token_count: int = 0
    chunk_index: int = 0

    def _flush_chunk(paras: list[str], idx: int) -> dict[str, Any]:
        text = "\n\n".join(paras)
        return {
            "id": f"{article['id']}-chunk-{idx:03d}",
            "text": text,
            "metadata": {
                "article_id": article["id"],
                "title": article["title"],
                "category": article["category"],
                "tags": ",".join(article.get("tags", [])),
                "last_updated": article.get("last_updated", ""),
                "applies_to": ",".join(article.get("applies_to", [])),
                "chunk_index": idx,
            },
        }

    for para in paragraphs:
        para_tokens = _approximate_token_count(para)

        if current_token_count + para_tokens > CHUNK_SIZE and current_paragraphs:
            # Flush current chunk
            chunks.append(_flush_chunk(current_paragraphs, chunk_index))
            chunk_index += 1

            # Overlap: retain tail of current chunk up to CHUNK_OVERLAP tokens
            overlap_text = " ".join(current_paragraphs)
            overlap_chars = CHUNK_OVERLAP * 4  # convert tokens back to chars
            overlap_snippet = overlap_text[-overlap_chars:] if len(overlap_text) > overlap_chars else overlap_text
            # Re-seed with overlap as first element
            current_paragraphs = [overlap_snippet]
            current_token_count = _approximate_token_count(overlap_snippet)

        current_paragraphs.append(para)
        current_token_count += para_tokens

    # Flush remaining
    if current_paragraphs:
        chunks.append(_flush_chunk(current_paragraphs, chunk_index))

    return chunks


# ---------------------------------------------------------------------------
# ChromaDB helpers
# ---------------------------------------------------------------------------

def _get_collection(persist_path: str, collection_name: str):
    """Initialise a persistent ChromaDB client and return the collection."""
    client = PersistentClient(
        path=persist_path,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def _already_ingested(collection, article_id: str) -> bool:
    """Return True if any chunk from this article_id already exists in ChromaDB."""
    try:
        results = collection.get(where={"article_id": article_id}, limit=1)
        return len(results["ids"]) > 0
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Main ingestion flow
# ---------------------------------------------------------------------------

def ingest_all() -> None:
    """Load all articles, chunk, embed, and persist into ChromaDB."""
    trace_id = str(uuid.uuid4())
    log.info("ingestion_started", trace_id=trace_id, articles_dir=str(ARTICLES_DIR))

    embedder = OllamaEmbedder()
    collection = _get_collection(CHROMA_PERSIST_PATH, CHROMA_COLLECTION_NAME)

    article_files = sorted(ARTICLES_DIR.glob("KB-*.json"))
    if not article_files:
        log.error("no_articles_found", trace_id=trace_id, path=str(ARTICLES_DIR))
        sys.exit(1)

    total_chunks_added = 0
    skipped_articles = 0

    for article_path in article_files:
        try:
            article: dict[str, Any] = json.loads(article_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            log.error("article_parse_failed", trace_id=trace_id, file=str(article_path), error=str(exc))
            continue

        article_id = article.get("id", article_path.stem)

        if _already_ingested(collection, article_id):
            log.info("article_skipped_already_ingested", trace_id=trace_id, article_id=article_id)
            skipped_articles += 1
            continue

        chunks = chunk_article(article)
        log.info(
            "article_chunked",
            trace_id=trace_id,
            article_id=article_id,
            num_chunks=len(chunks),
        )

        # Embed all chunks for this article in one batch
        texts = [c["text"] for c in chunks]
        try:
            embeddings = embedder.embed_batch(texts)
        except Exception as exc:
            log.error(
                "embedding_failed",
                trace_id=trace_id,
                article_id=article_id,
                error=str(exc),
            )
            continue

        ids = [c["id"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]

        try:
            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            total_chunks_added += len(chunks)
            log.info(
                "article_ingested",
                trace_id=trace_id,
                article_id=article_id,
                chunks_added=len(chunks),
            )
        except Exception as exc:
            log.error(
                "chroma_add_failed",
                trace_id=trace_id,
                article_id=article_id,
                error=str(exc),
            )

    log.info(
        "ingestion_complete",
        trace_id=trace_id,
        total_chunks_added=total_chunks_added,
        articles_skipped=skipped_articles,
        collection=CHROMA_COLLECTION_NAME,
        persist_path=CHROMA_PERSIST_PATH,
    )


if __name__ == "__main__":
    ingest_all()
