"""Retrieval facade.

:class:`Retriever` is the single entry point the API layer calls. It owns the
collection-name and metadata-filter plumbing and delegates to a strategy
selected by ``settings.retrieval_mode``. All four strategies — semantic, BM25,
hybrid, and rerank — are registered; an unknown mode raises a domain error
instead of failing obscurely.
"""

from __future__ import annotations

from typing import Protocol

import structlog

from app.config.constants import (
    RETRIEVAL_MODE_BM25,
    RETRIEVAL_MODE_HYBRID,
    RETRIEVAL_MODE_RERANK,
    RETRIEVAL_MODE_SEMANTIC,
)
from app.config.settings import Settings
from app.core.embeddings import EmbeddingService
from app.core.exceptions import ValidationError
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import Reranker, RerankRetriever
from app.retrieval.semantic import SemanticRetriever
from app.vectorstore import (
    ChromaVectorStore,
    MetadataFilter,
    VectorSearchResult,
    VectorStore,
)

__all__ = ["Retriever"]


class RetrievalStrategy(Protocol):
    """The common search contract every retrieval mode implements."""

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        collection: str | None = None,
        where: MetadataFilter | None = None,
    ) -> list[VectorSearchResult]: ...


class Retriever:
    """Runs the retrieval strategy configured by ``settings.retrieval_mode``."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        embedder: EmbeddingService | None = None,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._store = store or ChromaVectorStore(settings, logger)
        semantic = SemanticRetriever(
            settings,
            logger,
            embedder=embedder,
            store=self._store,
        )
        bm25 = BM25Retriever(settings, logger, store=self._store)
        hybrid = HybridRetriever(settings, logger, semantic=semantic, bm25=bm25)
        self._strategies: dict[str, RetrievalStrategy] = {
            RETRIEVAL_MODE_SEMANTIC: semantic,
            RETRIEVAL_MODE_BM25: bm25,
            RETRIEVAL_MODE_HYBRID: hybrid,
            RETRIEVAL_MODE_RERANK: RerankRetriever(
                settings, logger, hybrid=hybrid, reranker=reranker
            ),
        }

    @property
    def supported_modes(self) -> list[str]:
        """Return the retrieval modes implemented so far, sorted."""
        return sorted(self._strategies)

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        collection: str | None = None,
        where: MetadataFilter | None = None,
    ) -> list[VectorSearchResult]:
        """Run the configured strategy, returning ranked chunks."""
        mode = self._settings.retrieval_mode
        strategy = self._strategies.get(mode)
        if strategy is None:
            raise ValidationError(
                detail=(
                    f"Retrieval mode {mode!r} is not implemented yet. "
                    f"Available modes: {', '.join(self.supported_modes)}."
                )
            )
        return strategy.search(query, top_k=top_k, collection=collection, where=where)
