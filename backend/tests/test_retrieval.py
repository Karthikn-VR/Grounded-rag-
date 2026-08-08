"""Phase 6 — semantic retrieval tests.

Unit tests drive :class:`SemanticRetriever` and the :class:`Retriever` facade
against an in-memory Chroma store with a deterministic stub embedder, so no model
or network is involved. The integration test exercises the real pipeline
(ingest -> chunk -> embed -> store -> search) with a fake embedding model.
"""

from __future__ import annotations

import chromadb
import pytest
import structlog

from app.config.settings import Settings, get_settings
from app.core.exceptions import NotFoundError, ValidationError
from app.retrieval import Retriever, SemanticRetriever
from app.vectorstore import ChromaVectorStore, MetadataFilter, VectorRecord

COLLECTION = "docs"
DIMENSION = 4


class _StubEmbedder:
    """Deterministic embedder returning programmable per-text vectors."""

    def __init__(self, dim: int = DIMENSION) -> None:
        self.dim = dim
        self.vectors: dict[str, list[float]] = {}
        self.queries: list[str] = []

    def embed_one(self, text: str) -> list[float]:
        self.queries.append(text)
        return self.vectors.get(text, [0.0] * self.dim)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]


class _FakeModel:
    """Deterministic encoder used by the integration test."""

    def encode(self, sentences, *, batch_size, normalize_embeddings, show_progress_bar):
        return [
            [float((sum(ord(char) for char in sentence) + index) % 100) / 100 for index in range(DIMENSION)]
            for sentence in sentences
        ]


def _store() -> ChromaVectorStore:
    # chromadb's System is a process-level singleton, so every EphemeralClient
    # shares one store. Reset it so each test starts from a clean slate.
    client = chromadb.EphemeralClient(settings=chromadb.config.Settings(allow_reset=True))
    client.reset()
    return ChromaVectorStore(
        get_settings(),
        structlog.get_logger("test_retrieval"),
        client_factory=lambda: client,
    )


def _records(count: int = DIMENSION) -> list[VectorRecord]:
    """One-hot vectors so record ``i`` is the exact match for axis ``i``."""
    return [
        VectorRecord(
            id=f"r{index}",
            vector=[float(axis == index) for axis in range(DIMENSION)],
            text=f"record {index}",
            metadata={"page": index},
        )
        for index in range(count)
    ]


def _settings(**overrides: object) -> Settings:
    return Settings(vector_collection=COLLECTION, **overrides)


@pytest.fixture
def store() -> ChromaVectorStore:
    store_ = _store()
    store_.ensure_collection(COLLECTION, DIMENSION)
    store_.add(COLLECTION, _records())
    return store_


@pytest.fixture
def retriever(store: ChromaVectorStore) -> tuple[SemanticRetriever, _StubEmbedder]:
    embedder = _StubEmbedder()
    return (
        SemanticRetriever(
            _settings(),
            structlog.get_logger("test_retrieval"),
            embedder=embedder,
            store=store,
        ),
        embedder,
    )


# --------------------------------------------------------------------------- #
# SemanticRetriever
# --------------------------------------------------------------------------- #
def test_ranks_exact_match_first(retriever: tuple[SemanticRetriever, _StubEmbedder]) -> None:
    semantic, embedder = retriever
    embedder.vectors["query"] = [0.0, 1.0, 0.0, 0.0]
    results = semantic.search("query")
    ids = [result.id for result in results]
    assert ids[0] == "r1"
    assert set(ids) == {"r0", "r1", "r2", "r3"}
    assert results[0].score == pytest.approx(1.0)


def test_embeds_query_once(retriever: tuple[SemanticRetriever, _StubEmbedder]) -> None:
    semantic, embedder = retriever
    semantic.search("anything")
    assert embedder.queries == ["anything"]


def test_respects_top_k_override(retriever: tuple[SemanticRetriever, _StubEmbedder]) -> None:
    semantic, embedder = retriever
    embedder.vectors["query"] = [1.0, 0.0, 0.0, 0.0]
    results = semantic.search("query", top_k=2)
    assert len(results) == 2
    assert results[0].id == "r0"  # exact match first; the tie order is not deterministic


def test_uses_configured_default_top_k(store: ChromaVectorStore) -> None:
    embedder = _StubEmbedder()
    embedder.vectors["query"] = [1.0, 0.0, 0.0, 0.0]
    semantic = SemanticRetriever(
        _settings(default_top_k=2),
        structlog.get_logger("test_retrieval"),
        embedder=embedder,
        store=store,
    )
    results = semantic.search("query")
    assert len(results) == 2


def test_metadata_where_narrows_results(retriever: tuple[SemanticRetriever, _StubEmbedder]) -> None:
    semantic, embedder = retriever
    embedder.vectors["query"] = [0.0, 1.0, 0.0, 0.0]
    results = semantic.search("query", where=MetadataFilter({"page": 2}))
    assert [result.id for result in results] == ["r2"]


def test_unknown_collection_raises_not_found(retriever: tuple[SemanticRetriever, _StubEmbedder]) -> None:
    semantic, _ = retriever
    with pytest.raises(NotFoundError):
        semantic.search("query", collection="nope")


def test_empty_query_raises_validation(retriever: tuple[SemanticRetriever, _StubEmbedder]) -> None:
    semantic, embedder = retriever
    with pytest.raises(ValidationError):
        semantic.search("   ")
    assert embedder.queries == []  # never embedded


def test_zero_top_k_raises_validation(retriever: tuple[SemanticRetriever, _StubEmbedder]) -> None:
    semantic, _ = retriever
    with pytest.raises(ValidationError):
        semantic.search("query", top_k=0)


# --------------------------------------------------------------------------- #
# Retriever facade
# --------------------------------------------------------------------------- #
def test_facade_dispatches_to_semantic_mode(store: ChromaVectorStore) -> None:
    embedder = _StubEmbedder()
    embedder.vectors["query"] = [0.0, 0.0, 1.0, 0.0]
    facade = Retriever(
        _settings(retrieval_mode="semantic"),
        structlog.get_logger("test_retrieval"),
        embedder=embedder,
        store=store,
    )
    results = facade.search("query")
    assert results[0].id == "r2"
    assert embedder.queries == ["query"]


def test_facade_plumbs_collection_and_filter(store: ChromaVectorStore) -> None:
    embedder = _StubEmbedder()
    embedder.vectors["query"] = [0.0, 1.0, 0.0, 0.0]
    facade = Retriever(
        _settings(retrieval_mode="semantic"),
        structlog.get_logger("test_retrieval"),
        embedder=embedder,
        store=store,
    )
    results = facade.search("query", collection=COLLECTION, where=MetadataFilter({"page": 1}))
    assert [result.id for result in results] == ["r1"]


def test_facade_reports_supported_modes(store: ChromaVectorStore) -> None:
    facade = Retriever(
        _settings(),
        structlog.get_logger("test_retrieval"),
        embedder=_StubEmbedder(),
        store=store,
    )
    assert facade.supported_modes == ["bm25", "hybrid", "rerank", "semantic"]


def test_facade_unknown_mode_raises(store: ChromaVectorStore) -> None:
    facade = Retriever(
        _settings(retrieval_mode="unknown"),
        structlog.get_logger("test_retrieval"),
        embedder=_StubEmbedder(),
        store=store,
    )
    with pytest.raises(ValidationError) as excinfo:
        facade.search("query")
    assert "unknown" in str(excinfo.value)
    assert "bm25" in str(excinfo.value)
    assert "hybrid" in str(excinfo.value)
    assert "semantic" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# Integration
# --------------------------------------------------------------------------- #
def test_integration_ingest_chunk_embed_store_search() -> None:
    from app.core.embeddings import (  # noqa: PLC0415 - lazy import for integration test
        EmbeddingService,
    )
    from app.ingestion.chunker import (  # noqa: PLC0415 - lazy import for integration test
        Chunker,
    )
    from app.ingestion.pipeline import (  # noqa: PLC0415 - lazy import for integration test
        IngestionPipeline,
    )

    settings = get_settings()
    log = structlog.get_logger("test_retrieval")
    document = IngestionPipeline(settings, log).ingest_bytes(
        "guide.md",
        b"# Guide\n\nFirst section about installation.\n\n## Detail\n\nSecond section about configuration.",
    )
    chunks = Chunker(settings, log).chunk(document)
    embedder = EmbeddingService(settings, log, model_factory=lambda _name: _FakeModel())
    vectors = embedder.embed_many([chunk.text for chunk in chunks])

    store_ = _store()
    store_.ensure_collection(COLLECTION, DIMENSION)
    store_.add(
        COLLECTION,
        [
            VectorRecord(
                id=chunk.id,
                vector=vector,
                text=chunk.text,
                metadata={"document_id": chunk.document_id},
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
    )

    retriever = SemanticRetriever(settings, log, embedder=embedder, store=store_)
    results = retriever.search(chunks[0].text, collection=COLLECTION, top_k=3)
    assert results
    assert results[0].id == chunks[0].id
    assert results[0].score == pytest.approx(1.0)
