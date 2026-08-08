"""Phase 9 — cross-encoder reranking tests.

A deterministic fake model stands in for the cross-encoder, so the suite runs
without torch or network access. The fake records every predict call (pairs,
batch size, progress flag) and returns programmable per-text scores, which lets
the tests verify lazy loading, ordering flips, and error wrapping directly.
"""

from __future__ import annotations

import chromadb
import pytest
import structlog

from app.config.settings import Settings, get_settings
from app.core.exceptions import ExternalServiceError, ValidationError
from app.retrieval import Retriever
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import Reranker, RerankRetriever
from app.retrieval.semantic import SemanticRetriever
from app.vectorstore import (
    ChromaVectorStore,
    VectorRecord,
    VectorSearchResult,
)

COLLECTION = "docs"
DIMENSION = 4


class _FakeModel:
    """Deterministic cross-encoder with programmable per-text scores."""

    def __init__(self, name: str = "fake") -> None:
        self.name = name
        self.calls: list[tuple[list[tuple[str, str]], int, bool]] = []
        self.scores_by_text: dict[str, float] = {}
        self.raise_on_predict = False

    def predict(
        self,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
    ) -> list[float]:
        if self.raise_on_predict:
            raise RuntimeError("predict exploded")
        self.calls.append((list(pairs), batch_size, show_progress_bar))
        return [self.scores_by_text.get(candidate, 0.0) for _, candidate in pairs]


class _StubEmbedder:
    """Deterministic embedder returning programmable per-text vectors."""

    def __init__(self, dim: int = DIMENSION) -> None:
        self.dim = dim
        self.vectors: dict[str, list[float]] = {}

    def embed_one(self, text: str) -> list[float]:
        return self.vectors.get(text, [0.0] * self.dim)


def _result(result_id: str, text: str) -> VectorSearchResult:
    return VectorSearchResult(id=result_id, score=0.5, text=text, metadata={"page": 1})


def _settings(**overrides: object) -> Settings:
    return Settings(vector_collection=COLLECTION, **overrides)


def _reranker(fake: _FakeModel, **overrides: object) -> Reranker:
    return Reranker(
        _settings(**overrides),
        structlog.get_logger("test_reranker"),
        model_factory=lambda _name: fake,
    )


# --------------------------------------------------------------------------- #
# Reranker
# --------------------------------------------------------------------------- #
def test_rerank_flips_ordering_to_match_model() -> None:
    fake = _FakeModel()
    fake.scores_by_text = {"gamma": 0.99, "beta": 0.5, "alpha": 0.1}
    candidates = [_result("c0", "alpha"), _result("c1", "beta"), _result("c2", "gamma")]
    reranked = _reranker(fake).rerank("query", candidates)
    assert [result.id for result in reranked] == ["c2", "c1", "c0"]
    assert reranked[0].score == pytest.approx(0.99)
    assert reranked[2].score == pytest.approx(0.1)


def test_rerank_preserves_text_and_metadata() -> None:
    fake = _FakeModel()
    fake.scores_by_text = {"gamma": 0.9, "alpha": 0.4}
    candidates = [_result("c0", "alpha"), _result("c2", "gamma")]
    reranked = _reranker(fake).rerank("query", candidates)
    assert reranked[0].id == "c2"
    assert reranked[0].text == "gamma"
    assert reranked[0].metadata == {"page": 1}


def test_model_is_loaded_lazily_and_cached() -> None:
    fake = _FakeModel()
    calls: list[str] = []
    reranker = Reranker(
        _settings(),
        structlog.get_logger("test_reranker"),
        model_factory=lambda name: calls.append(name) or fake,
    )
    assert calls == []  # construction must not touch the model

    reranker.rerank("query", [_result("c0", "alpha")])
    reranker.rerank("query", [_result("c0", "alpha")])
    assert calls == [get_settings().reranker_model]  # loaded once, then cached


def test_load_failure_raises_external_service_error() -> None:
    def _boom(_name: str) -> object:
        raise RuntimeError("load exploded")

    reranker = Reranker(
        _settings(),
        structlog.get_logger("test_reranker"),
        model_factory=_boom,
    )
    with pytest.raises(ExternalServiceError) as excinfo:
        reranker.rerank("query", [_result("c0", "alpha")])
    assert "reranker" in str(excinfo.value).lower()


def test_predict_failure_raises_external_service_error() -> None:
    fake = _FakeModel()
    fake.raise_on_predict = True
    with pytest.raises(ExternalServiceError) as excinfo:
        _reranker(fake).rerank("query", [_result("c0", "alpha")])
    assert "scoring" in str(excinfo.value).lower()


def test_batch_size_and_progress_flag_are_passed_through() -> None:
    fake = _FakeModel()
    reranker = _reranker(fake, reranker_batch_size=2)
    candidates = [_result(f"c{i}", f"text {i}") for i in range(3)]
    reranker.rerank("query", candidates)
    assert len(fake.calls) == 1
    pairs, batch_size, show_progress_bar = fake.calls[0]
    assert batch_size == 2
    assert show_progress_bar is False
    assert pairs == [("query", "text 0"), ("query", "text 1"), ("query", "text 2")]


def test_empty_candidates_returns_empty_without_loading_model() -> None:
    fake = _FakeModel()
    calls: list[str] = []
    reranker = Reranker(
        _settings(),
        structlog.get_logger("test_reranker"),
        model_factory=lambda name: calls.append(name) or fake,
    )
    assert reranker.rerank("query", []) == []
    assert calls == []


def test_empty_query_raises_validation() -> None:
    with pytest.raises(ValidationError):
        _reranker(_FakeModel()).rerank("   ", [_result("c0", "alpha")])


# --------------------------------------------------------------------------- #
# RerankRetriever
# --------------------------------------------------------------------------- #
def _records() -> list[VectorRecord]:
    # r0 matches the keyword "alpha"; r1 is semantically close to the query.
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
        structlog.get_logger("test_reranker"),
        client_factory=lambda: client,
    )


def _seeded_store() -> ChromaVectorStore:
    store_ = _store()
    store_.ensure_collection(COLLECTION, DIMENSION)
    store_.add(COLLECTION, _records())
    return store_


def _hybrid(store: ChromaVectorStore, embedder: _StubEmbedder, **overrides: object) -> HybridRetriever:
    settings = _settings(**overrides)
    log = structlog.get_logger("test_reranker")
    return HybridRetriever(
        settings,
        log,
        semantic=SemanticRetriever(settings, log, embedder=embedder, store=store),
        bm25=BM25Retriever(settings, log, store=store),
    )


def test_rerank_retriever_overrides_hybrid_order() -> None:
    # Hybrid ranks r0 first (keyword hit); the reranker scores r1 higher, so the
    # final answer must flip to r1.
    store_ = _seeded_store()
    embedder = _StubEmbedder()
    embedder.vectors["alpha"] = [0, 1, 0, 0]
    settings = _settings()
    log = structlog.get_logger("test_reranker")
    fake = _FakeModel()
    fake.scores_by_text = {"alpha protocol detail": 0.1, "beta gamma delta": 0.99}
    retriever = RerankRetriever(
        settings,
        log,
        hybrid=_hybrid(store_, embedder),
        reranker=_reranker(fake),
    )
    results = retriever.search("alpha", top_k=1)
    assert [result.id for result in results] == ["r1"]
    assert results[0].score == pytest.approx(0.99)


def test_rerank_retriever_trim_to_top_k() -> None:
    store_ = _seeded_store()
    embedder = _StubEmbedder()
    embedder.vectors["alpha"] = [0, 1, 0, 0]
    fake = _FakeModel()
    fake.scores_by_text = {"alpha protocol detail": 0.1, "beta gamma delta": 0.99}
    retriever = RerankRetriever(
        _settings(),
        structlog.get_logger("test_reranker"),
        hybrid=_hybrid(store_, embedder),
        reranker=_reranker(fake),
    )
    results = retriever.search("alpha", top_k=2)
    assert [result.id for result in results] == ["r1", "r0"]


def test_rerank_retriever_empty_query_raises() -> None:
    retriever = RerankRetriever(
        _settings(),
        structlog.get_logger("test_reranker"),
        hybrid=_hybrid(_seeded_store(), _StubEmbedder()),
        reranker=_reranker(_FakeModel()),
    )
    with pytest.raises(ValidationError):
        retriever.search("   ")


def test_facade_dispatches_to_rerank_mode() -> None:
    store_ = _seeded_store()
    embedder = _StubEmbedder()
    embedder.vectors["alpha"] = [0, 1, 0, 0]
    fake = _FakeModel()
    fake.scores_by_text = {"alpha protocol detail": 0.1, "beta gamma delta": 0.99}
    facade = Retriever(
        _settings(retrieval_mode="rerank"),
        structlog.get_logger("test_reranker"),
        embedder=embedder,
        store=store_,
        reranker=_reranker(fake),
    )
    results = facade.search("alpha", top_k=1)
    assert [result.id for result in results] == ["r1"]
