"""
retrieval/embedder.py — Ollama nomic-embed-text Wrapper

Responsibility:
    Provide a clean interface for generating text embeddings using the
    Ollama-hosted nomic-embed-text model. Supports single-text and batch
    embedding. Embeddings are used by both the ingest pipeline and the
    real-time retriever. Sensitive text never leaves the local machine.
"""

import os
from typing import Any

import httpx
import structlog

log: structlog.BoundLogger = structlog.get_logger().bind(module="embedder")

_DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
_DEFAULT_EMBED_MODEL = "nomic-embed-text"
_EMBED_ENDPOINT = "/api/embeddings"
_HTTP_TIMEOUT_SECONDS = 30.0


class EmbeddingError(Exception):
    """Raised when the Ollama embedding API fails."""


class OllamaEmbedder:
    """
    Wraps the Ollama /api/embeddings endpoint for nomic-embed-text.

    Usage:
        embedder = OllamaEmbedder()
        vector = embedder.embed("What is CloudDash?")
        vectors = embedder.embed_batch(["text1", "text2"])
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = _HTTP_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url: str = (
            base_url
            or os.getenv("OLLAMA_BASE_URL", _DEFAULT_OLLAMA_BASE_URL)
        ).rstrip("/")
        self.model: str = model or os.getenv(
            "OLLAMA_EMBED_MODEL", _DEFAULT_EMBED_MODEL
        )
        self.timeout = timeout
        self._endpoint = f"{self.base_url}{_EMBED_ENDPOINT}"

        log.info(
            "embedder_initialized",
            base_url=self.base_url,
            model=self.model,
        )

    def embed(self, text: str) -> list[float]:
        """
        Embed a single text string.

        Args:
            text: The text to embed.

        Returns:
            A list of floats representing the embedding vector.

        Raises:
            EmbeddingError: If the Ollama API call fails.
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text.")

        payload: dict[str, Any] = {"model": self.model, "prompt": text}

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self._endpoint, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            log.error(
                "embed_http_error",
                status_code=exc.response.status_code,
                text_preview=text[:80],
            )
            raise EmbeddingError(
                f"Ollama API returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.RequestError as exc:
            log.error("embed_request_error", error=str(exc), endpoint=self._endpoint)
            raise EmbeddingError(
                f"Failed to reach Ollama at {self._endpoint}: {exc}"
            ) from exc

        embedding = data.get("embedding")
        if not embedding or not isinstance(embedding, list):
            raise EmbeddingError(
                f"Unexpected Ollama response shape: {list(data.keys())}"
            )

        return embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts, making one API call per text.

        Ollama's /api/embeddings endpoint processes one prompt per call.
        We handle batching here sequentially with structured logging per item.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors, in the same order as the input.

        Raises:
            EmbeddingError: If any individual embedding call fails.
        """
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for i, text in enumerate(texts):
            log.debug("embedding_batch_item", index=i, total=len(texts), preview=text[:60])
            try:
                vec = self.embed(text)
                embeddings.append(vec)
            except EmbeddingError:
                log.error(
                    "batch_item_embedding_failed",
                    index=i,
                    total=len(texts),
                    preview=text[:80],
                )
                raise

        log.info("batch_embedding_complete", count=len(embeddings), model=self.model)
        return embeddings

    def get_embedding_dimension(self) -> int:
        """
        Return the dimension of the embedding vectors produced by this model.
        nomic-embed-text produces 768-dimensional vectors.
        Verified by embedding a test string and checking vector length.
        """
        test_vec = self.embed("dimension check")
        return len(test_vec)
