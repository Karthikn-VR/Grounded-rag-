"""Embedding service.

Wraps a sentence-transformer model behind a small, testable interface:

- the model is loaded **lazily** on first use and cached as a singleton, so
  importing this module (or the whole app) never touches the heavy torch
  runtime;
- ``model_factory`` is injectable, which lets tests substitute a deterministic
  fake and keeps the real model out of CI;
- text is embedded in configurable batches with an in-memory LRU cache, so
  repeated texts are never re-encoded.

Vectors are returned as plain ``list[float]`` so they serialize cleanly into
the vector store layer.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Protocol

import structlog

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, ValidationError

__all__ = ["EmbeddingModel", "EmbeddingService"]


class EmbeddingModel(Protocol):
    """The model surface the service depends on (duck-typed)."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> Any: ...


def _load_model(model_name: str) -> EmbeddingModel:
    """Construct a SentenceTransformer for ``model_name``.

    The import is deferred so that importing this module never pulls in the
    heavy torch runtime; it is only needed when a real model is loaded.
    """
    from sentence_transformers import (  # noqa: PLC0415 - deferred to keep torch optional
        SentenceTransformer,
    )

    return SentenceTransformer(model_name)


class EmbeddingService:
    """Encodes texts into vectors with batching and caching."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        model_factory: Callable[[str], EmbeddingModel] | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._model_factory = model_factory or _load_model
        self._model: EmbeddingModel | None = None
        self._cache: OrderedDict[str, list[float]] = OrderedDict()

    def embed_one(self, text: str) -> list[float]:
        """Embed a single text into a vector."""
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts, preserving order, reusing cached vectors."""
        if not texts:
            return []
        self._validate(texts)

        vectors: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for index, text in enumerate(texts):
            cached = self._cache_get(text)
            if cached is not None:
                vectors[index] = cached
            else:
                missing_indices.append(index)
                missing_texts.append(text)

        if missing_texts:
            encoded = self._encode(missing_texts)
            for index, text, vector in zip(missing_indices, missing_texts, encoded, strict=True):
                self._cache_put(text, vector)
                vectors[index] = vector

        return [vector for vector in vectors if vector is not None]

    def _validate(self, texts: list[str]) -> None:
        for text in texts:
            if not isinstance(text, str):
                raise ValidationError(detail=f"Cannot embed non-string value: {type(text).__name__}.")
            if not text.strip():
                raise ValidationError(detail="Cannot embed empty or whitespace-only text.")

    def _encode(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch through the model, translating failures to domain errors."""
        model = self._get_model()
        try:
            raw = model.encode(
                texts,
                batch_size=self._settings.embedding_batch_size,
                normalize_embeddings=self._settings.embedding_normalize,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise ExternalServiceError(detail=f"Embedding failed: {exc}") from exc

        vectors = [[float(value) for value in row] for row in raw]
        self._check_dimensions(vectors)
        return vectors

    def _get_model(self) -> EmbeddingModel:
        """Return the cached model, loading it on first use."""
        if self._model is None:
            try:
                self._model = self._model_factory(self._settings.embedding_model)
            except Exception as exc:
                raise ExternalServiceError(
                    detail=f"Could not load embedding model {self._settings.embedding_model!r}: {exc}"
                ) from exc
            self._logger.info(
                "embedding_model_loaded", model=self._settings.embedding_model
            )
        return self._model

    def _check_dimensions(self, vectors: list[list[float]]) -> None:
        if not vectors:
            return
        actual = len(vectors[0])
        expected = self._settings.embedding_dim
        if actual != expected:
            self._logger.warning(
                "embedding_dimension_mismatch",
                expected=expected,
                actual=actual,
                model=self._settings.embedding_model,
            )

    def _cache_get(self, text: str) -> list[float] | None:
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        return None

    def _cache_put(self, text: str, vector: list[float]) -> None:
        if text in self._cache:
            self._cache.move_to_end(text)
            self._cache[text] = vector
            return
        self._cache[text] = vector
        if len(self._cache) > self._settings.embedding_cache_size:
            self._cache.popitem(last=False)
