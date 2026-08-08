"""Hybrid retrieval with reciprocal rank fusion.

:class:`HybridRetriever` runs semantic and BM25 search in parallel, then merges
the two rankings with Reciprocal Rank Fusion: each backend contributes
``1 / (rrf_k + rank)`` per candidate, and candidates are ranked by the sum.
Fusion consumes ranks rather than raw scores, so the unbounded BM25 score and
the ``[0, 1]`` cosine similarity coexist cleanly. The pure :func:`fuse` helper
is module-level so tests can drive it directly.

Candidate depth: each backend fetches ``max(top_k, hybrid_candidates)`` results
so fusion has headroom to reorder; the fused list is then trimmed to ``top_k``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import structlog

from app.config.settings import Settings
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.semantic import SemanticRetriever
from app.retrieval.utils import validate_search_args
from app.vectorstore import MetadataFilter, VectorSearchResult

__all__ = ["HybridRetriever", "fuse"]


def fuse(rankings: Sequence[list[VectorSearchResult]], k: float) -> list[VectorSearchResult]:
    """Merge best-first ranked lists with reciprocal rank fusion.

    Every candidate accrues ``1 / (k + rank)`` for each list it appears in;
    results are ordered by that sum, descending. Ties are broken by id so the
    output order is fully deterministic.
    """
    scores: dict[str, float] = defaultdict(float)
    first_seen: dict[str, VectorSearchResult] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            scores[result.id] += 1.0 / (k + rank)
            first_seen.setdefault(result.id, result)

    fused = [
        VectorSearchResult(
            id=result.id,
            score=round(scores[result.id], 6),
            text=result.text,
            metadata=result.metadata,
        )
        for result in first_seen.values()
    ]
    fused.sort(key=lambda result: (-result.score, result.id))
    return fused


class HybridRetriever:
    """Fuses semantic and BM25 rankings via reciprocal rank fusion."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        semantic: SemanticRetriever | None = None,
        bm25: BM25Retriever | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._semantic = semantic or SemanticRetriever(settings, logger)
        self._bm25 = bm25 or BM25Retriever(settings, logger)

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        collection: str | None = None,
        where: MetadataFilter | None = None,
    ) -> list[VectorSearchResult]:
        """Run both backends, fuse their rankings, and return the ``top_k``."""
        limit = top_k if top_k is not None else self._settings.default_top_k
        name = collection or self._settings.vector_collection
        validate_search_args(query, limit)
        candidates = max(limit, self._settings.hybrid_candidates)

        semantic_results = self._semantic.search(
            query, top_k=candidates, collection=name, where=where
        )
        bm25_results = self._bm25.search(
            query, top_k=candidates, collection=name, where=where
        )
        results = fuse([semantic_results, bm25_results], k=self._settings.rrf_k)[:limit]
        self._logger.info(
            "hybrid_search",
            collection=name,
            top_k=limit,
            candidates=candidates,
            semantic_hits=len(semantic_results),
            bm25_hits=len(bm25_results),
            hits=len(results),
        )
        return results
