"""Semantic retrieval.

:class:`SemanticRetriever` turns a natural-language query into ranked chunks:
it embeds the query with the shared :class:`EmbeddingService`, then runs cosine
similarity search against a :class:`VectorStore`. Both collaborators are
injectable — production wires in the real services (which load their heavy
dependencies lazily), while tests substitute deterministic fakes.
"""

from __future__ import annotations

import structlog

from app.config.settings import Settings
from app.core.embeddings import EmbeddingService
from app.retrieval.utils import validate_search_args
from app.vectorstore import (
    ChromaVectorStore,
    MetadataFilter,
    VectorSearchResult,
    VectorStore,
)

__all__ = ["SemanticRetriever"]


class SemanticRetriever:
    """Ranks stored chunks against a query via embedding + vector search."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        embedder: EmbeddingService | None = None,
        store: VectorStore | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._embedder = embedder or EmbeddingService(settings, logger)
        self._store = store or ChromaVectorStore(settings, logger)

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        collection: str | None = None,
        where: MetadataFilter | None = None,
    ) -> list[VectorSearchResult]:
        """Return the ``top_k`` chunks most similar to ``query``, best first.

        ``top_k`` and ``collection`` default to the configured values; ``where``
        narrows the search to a subset of records by metadata. Scores come from
        the vector store unchanged (higher similarity = better).
        """
        limit = top_k if top_k is not None else self._settings.default_top_k
        name = collection or self._settings.vector_collection
        validate_search_args(query, limit)

        vector = self._embedder.embed_one(query)
        results = self._store.search(name, vector, limit, where=where)
        self._logger.info(
            "semantic_search",
            collection=name,
            top_k=limit,
            filtered=where is not None,
            hits=len(results),
        )
        return results
