"""Cross-encoder reranking.

:class:`Reranker` is the precision stage on top of candidate retrieval. It
mirrors :class:`EmbeddingService` exactly: the cross-encoder is loaded lazily on
first use (so importing this module never pulls in the heavy torch runtime) and
is injectable via ``model_factory`` so tests substitute a deterministic fake.
``(query, candidate)`` pairs are scored in one batched predict call, and
candidates are re-sorted by the relevance scores, best first.

:class:`RerankRetriever` wires reranking into retrieval: it runs the hybrid
strategy, re-ranks the fused candidates, then trims back to ``top_k``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import structlog

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, ValidationError
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.utils import validate_search_args
from app.vectorstore import MetadataFilter, VectorSearchResult

__all__ = ["RerankModel", "RerankRetriever", "Reranker"]


class RerankModel(Protocol):
    """The model surface the service depends on (duck-typed)."""

    def predict(
        self,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
    ) -> Any: ...


def _load_model(model_name: str) -> RerankModel:
    """Construct a cross-encoder for ``model_name``.

    The import is deferred so that importing this module never pulls in the
    heavy torch runtime; it is only needed when a real model is loaded.
    """
    from sentence_transformers import (  # noqa: PLC0415 - deferred to keep torch optional
        CrossEncoder,
    )

    return CrossEncoder(model_name)


class Reranker:
    """Scores ``(query, candidate)`` pairs with a cross-encoder and re-sorts."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        model_factory: Callable[[str], RerankModel] | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._model_factory = model_factory or _load_model
        self._model: RerankModel | None = None

    def rerank(
        self,
        query: str,
        candidates: list[VectorSearchResult],
    ) -> list[VectorSearchResult]:
        """Re-sort ``candidates`` by cross-encoder relevance to ``query``."""
        if not candidates:
            return []
        if not query or not query.strip():
            raise ValidationError(detail="Query must be non-empty text.")

        model = self._get_model()
        scores = self._score_pairs(model, [(query, candidate.text) for candidate in candidates])
        reranked = [
            VectorSearchResult(
                id=candidate.id,
                score=float(score),
                text=candidate.text,
                metadata=candidate.metadata,
            )
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda result: (-result.score, result.id))
        self._logger.info("rerank", candidates=len(candidates))
        return reranked

    def _score_pairs(self, model: RerankModel, pairs: list[tuple[str, str]]) -> list[float]:
        """Score pairs in one batched predict call, translating failures to domain errors."""
        try:
            raw = model.predict(
                pairs,
                batch_size=self._settings.reranker_batch_size,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise ExternalServiceError(detail=f"Reranker scoring failed: {exc}") from exc
        return [float(value) for value in raw]

    def _get_model(self) -> RerankModel:
        """Return the cached model, loading it on first use."""
        if self._model is None:
            try:
                self._model = self._model_factory(self._settings.reranker_model)
            except Exception as exc:
                raise ExternalServiceError(
                    detail=f"Could not load reranker model {self._settings.reranker_model!r}: {exc}"
                ) from exc
            self._logger.info("reranker_model_loaded", model=self._settings.reranker_model)
        return self._model


class RerankRetriever:
    """Runs hybrid retrieval, re-ranks the fused candidates, trims to top_k."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        hybrid: HybridRetriever | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._hybrid = hybrid or HybridRetriever(settings, logger)
        self._reranker = reranker or Reranker(settings, logger)

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        collection: str | None = None,
        where: MetadataFilter | None = None,
    ) -> list[VectorSearchResult]:
        """Fetch candidates via hybrid fusion, then re-rank and trim to ``top_k``."""
        limit = top_k if top_k is not None else self._settings.default_top_k
        name = collection or self._settings.vector_collection
        validate_search_args(query, limit)
        candidates = max(limit, self._settings.hybrid_candidates)
        fused = self._hybrid.search(query, top_k=candidates, collection=name, where=where)
        reranked = self._reranker.rerank(query, fused)
        results = reranked[:limit]
        self._logger.info(
            "rerank_search",
            collection=name,
            top_k=limit,
            candidates=len(fused),
            hits=len(results),
        )
        return results
