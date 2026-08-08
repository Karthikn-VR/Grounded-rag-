"""Phase 8 — hybrid retrieval + RRF tests.

The pure :func:`fuse` helper is tested head-on (dedup, rank math, deterministic
ties). :class:`HybridRetriever` is exercised through a real in-memory Chroma
store with a stub embedder, including the fixture where fusion beats either
backend alone. Everything is hermetic — no model, no network.
"""

from __future__ import annotations

import chromadb
import pytest
import structlog

from app.config.settings import Settings, get_settings
from app.core.exceptions import ValidationError
from app.retrieval import Retriever
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever, fuse
from app.retrieval.semantic import SemanticRetriever
from app.vectorstore import (
    ChromaVectorStore,
    MetadataFilter,
    VectorRecord,
    VectorSearchResult,
)

COLLECTION = "docs"
DIMENSION = 4
K = 60


class _StubEmbedder:
    """Deterministic embedder returning programmable per-text vectors."""

    def __init__(self, dim: int = DIMENSION) -> None:
        self.dim = dim
        self.vectors: dict[str, list[float]] = {}
        self.queries: list[str] = []

    def embed_one(self, text: str) -> list[float]:
        self.queries.append(text)
        return self.vectors.get(text, [0.0] * self.dim)


def _result(result_id: str, score: float = 0.5) -> VectorSearchResult:
    return VectorSearchResult(id=result_id, score=score, text=f"text {result_id}", metadata={})


# --------------------------------------------------------------------------- #
# fuse() — the pure RRF function
# --------------------------------------------------------------------------- #
def test_fuse_merges_rankings_and_dedupes() -> None:
    fused = fuse([[_result("a"), _result("b")], [_result("b"), _result("c")]], k=K)
    assert [result.id for result in fused] == ["b", "a", "c"]
    # "b" appears in both rankings but is reported once.
    assert len(fused) == 3


def test_fuse_single_ranking_preserves_order() -> None:
    fused = fuse([[_result("x"), _result("y"), _result("z")]], k=K)
    assert [result.id for result in fused] == ["x", "y", "z"]
    # fuse() reports scores rounded to 6 decimals.
    assert fused[0].score == pytest.approx(round(1 / (K + 1), 6))


def test_fuse_assigns_rrf_scores() -> None:
    # a ranks 1 in both lists; b ranks 2 in one. a must score higher.
    fused = fuse([[_result("a"), _result("b")], [_result("a")]], k=K)
    assert fused[0].id == "a"
    assert fused[0].score == pytest.approx(round(2 / (K + 1), 6))


def test_fuse_tie_break_is_deterministic() -> None:
    # "b" and "a" each rank 1 in a different list, so they tie on RRF score;
    # the id tie-break must resolve them in a stable order.
    first = fuse([[_result("b")], [_result("a")]], k=K)
    second = fuse([[_result("b")], [_result("a")]], k=K)
    assert [result.id for result in first] == ["a", "b"]
    assert [result.id for result in second] == ["a", "b"]


def test_fuse_empty_rankings_returns_empty() -> None:
    assert fuse([], k=K) == []
    assert fuse([[], []], k=K) == []


# --------------------------------------------------------------------------- #
# HybridRetriever
# --------------------------------------------------------------------------- #
def _records() -> list[VectorRecord]:
    # r0 matches the keyword "alpha" but is semantically far from the query;
    # r1 is semantically close but shares no keyword with it.
    return [
        VectorRecord(id="r0", vector=[1, 0, 0, 0], text="alpha protocol detail", metadata={"page": 1}),
        VectorRecord(id="r1", vector=[0, 1, 0, 0], text="beta gamma delta", metadata={"page": 2}),
    ]


def _store() -> ChromaVectorStore:
    # chromadb's System is a process-level singleton, so every EphemeralClient
    # shares one store. Reset it so each test starts from a clean slate.
    client = chromadb.EphemeralClient(settings=chromadb.config.Settings(allow_reset=True))
    client.reset()
    return ChromaVectorStore(
        get_settings(),
        structlog.get_logger("test_hybrid"),
        client_factory=lambda: client,
    )


def _settings(**overrides: object) -> Settings:
    return Settings(vector_collection=COLLECTION, **overrides)


def _hybrid(store: ChromaVectorStore, embedder: _StubEmbedder, **overrides: object) -> HybridRetriever:
    settings = _settings(**overrides)
    log = structlog.get_logger("test_hybrid")
    return HybridRetriever(
        settings,
        log,
        semantic=SemanticRetriever(settings, log, embedder=embedder, store=store),
        bm25=BM25Retriever(settings, log, store=store),
    )


def _seeded_store() -> ChromaVectorStore:
    store_ = _store()
    store_.ensure_collection(COLLECTION, DIMENSION)
    store_.add(COLLECTION, _records())
    return store_


def test_fusion_lifts_keyword_hit_bm25_found() -> None:
    # Semantic alone ranks r0 last; BM25 alone misses r1. Fusion surfaces r0
    # first while keeping r1 — the combined ranking beats either backend alone.
    store_ = _seeded_store()
    embedder = _StubEmbedder()
    embedder.vectors["alpha"] = [0, 1, 0, 0]  # closest to r1
    results = _hybrid(store_, embedder).search("alpha", top_k=2)
    assert [result.id for result in results] == ["r0", "r1"]
    assert results[0].score > results[1].score


def test_fusion_retains_semantic_only_hit() -> None:
    # "epsilon" appears in no chunk text, so only semantic search can surface
    # r1; r0 trails at score 0.0 but is still returned within top_k.
    store_ = _seeded_store()
    embedder = _StubEmbedder()
    embedder.vectors["epsilon"] = [0, 1, 0, 0]
    results = _hybrid(store_, embedder).search("epsilon", top_k=2)
    assert [result.id for result in results] == ["r1", "r0"]


def test_respects_top_k() -> None:
    store_ = _seeded_store()
    embedder = _StubEmbedder()
    embedder.vectors["alpha"] = [0, 1, 0, 0]
    results = _hybrid(store_, embedder).search("alpha", top_k=1)
    assert [result.id for result in results] == ["r0"]


def test_uses_configured_default_top_k() -> None:
    store_ = _seeded_store()
    embedder = _StubEmbedder()
    embedder.vectors["alpha"] = [0, 1, 0, 0]
    results = _hybrid(store_, embedder, default_top_k=1).search("alpha")
    assert len(results) == 1


def test_where_narrows_both_backends() -> None:
    store_ = _seeded_store()
    embedder = _StubEmbedder()
    embedder.vectors["alpha"] = [0, 1, 0, 0]
    results = _hybrid(store_, embedder).search(
        "alpha", top_k=2, where=MetadataFilter({"page": 1})
    )
    assert [result.id for result in results] == ["r0"]


def test_empty_query_raises_validation() -> None:
    store_ = _seeded_store()
    with pytest.raises(ValidationError):
        _hybrid(store_, _StubEmbedder()).search("   ")


def test_facade_dispatches_to_hybrid_mode() -> None:
    store_ = _seeded_store()
    embedder = _StubEmbedder()
    embedder.vectors["alpha"] = [0, 1, 0, 0]
    facade = Retriever(
        _settings(retrieval_mode="hybrid"),
        structlog.get_logger("test_hybrid"),
        embedder=embedder,
        store=store_,
    )
    results = facade.search("alpha", top_k=2)
    assert [result.id for result in results] == ["r0", "r1"]
