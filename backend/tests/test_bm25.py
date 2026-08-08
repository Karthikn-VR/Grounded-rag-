"""Phase 7 — BM25 keyword retrieval tests.

Runs :class:`BM25Retriever` and its facade wiring against an in-memory Chroma
store. The store only needs texts + metadata for lexical search, so records use
one-hot placeholder vectors to satisfy the dimension check. Everything is
hermetic — no model, no network.
"""

from __future__ import annotations

import chromadb
import pytest
import structlog

from app.config.settings import Settings, get_settings
from app.core.exceptions import NotFoundError, ValidationError
from app.retrieval import BM25Retriever, Retriever
from app.vectorstore import ChromaVectorStore, MetadataFilter, VectorRecord

COLLECTION = "docs"
DIMENSION = 4


def _records() -> list[VectorRecord]:
    return [
        VectorRecord(id="r0", vector=[1, 0, 0, 0], text="The quick brown fox jumps over the lazy dog.", metadata={"page": 1}),
        VectorRecord(id="r1", vector=[0, 1, 0, 0], text="BM25 ranks documents by term frequency.", metadata={"page": 2}),
        VectorRecord(id="r2", vector=[0, 0, 1, 0], text="The brown bear lives in the woods.", metadata={"page": 3}),
        VectorRecord(id="r3", vector=[0, 0, 0, 1], text="Vector search finds semantically similar text.", metadata={"page": 4}),
    ]


def _store() -> ChromaVectorStore:
    # chromadb's System is a process-level singleton, so every EphemeralClient
    # shares one store. Reset it so each test starts from a clean slate.
    client = chromadb.EphemeralClient(settings=chromadb.config.Settings(allow_reset=True))
    client.reset()
    return ChromaVectorStore(
        get_settings(),
        structlog.get_logger("test_bm25"),
        client_factory=lambda: client,
    )


def _store_with(records: list[VectorRecord]) -> ChromaVectorStore:
    store_ = _store()
    store_.ensure_collection(COLLECTION, DIMENSION)
    store_.add(COLLECTION, records)
    return store_


def _settings(**overrides: object) -> Settings:
    return Settings(vector_collection=COLLECTION, **overrides)


def _retriever(store: ChromaVectorStore, **overrides: object) -> BM25Retriever:
    return BM25Retriever(
        _settings(**overrides),
        structlog.get_logger("test_bm25"),
        store=store,
    )


@pytest.fixture
def store() -> ChromaVectorStore:
    return _store_with(_records())


# --------------------------------------------------------------------------- #
# Ranking
# --------------------------------------------------------------------------- #
def test_ranks_keyword_hits_by_relevance(store: ChromaVectorStore) -> None:
    retriever = _retriever(store)
    results = retriever.search("brown")
    # r0 and r2 both contain "brown" once; r2 is shorter, so length
    # normalization ranks it above r0.
    assert [result.id for result in results] == ["r2", "r0"]
    assert [result.score for result in results] == sorted(
        (result.score for result in results), reverse=True
    )


def test_term_frequency_orders_hits() -> None:
    store_ = _store_with([
        VectorRecord(id="r0", vector=[1, 0, 0, 0], text="alpha alpha alpha", metadata={"page": 1}),
        VectorRecord(id="r1", vector=[0, 1, 0, 0], text="alpha", metadata={"page": 2}),
    ])
    results = _retriever(store_).search("alpha")
    assert [result.id for result in results] == ["r0", "r1"]


def test_returns_vector_search_result_shape(store: ChromaVectorStore) -> None:
    results = _retriever(store).search("semantically")
    assert [result.id for result in results] == ["r3"]
    assert results[0].text == "Vector search finds semantically similar text."
    assert results[0].metadata == {"page": 4}
    assert isinstance(results[0].score, float)


# --------------------------------------------------------------------------- #
# Tokenization
# --------------------------------------------------------------------------- #
def test_query_is_case_insensitive(store: ChromaVectorStore) -> None:
    results = _retriever(store).search("FOX")
    assert results and results[0].id == "r0"


def test_stopword_only_query_returns_empty(store: ChromaVectorStore) -> None:
    assert _retriever(store).search("the and of") == []


def test_keyword_hit_a_vector_search_would_miss(store: ChromaVectorStore) -> None:
    # A rare exact term that semantic similarity would not surface.
    results = _retriever(store).search("semantically")
    assert [result.id for result in results] == ["r3"]


def test_no_matching_terms_returns_empty(store: ChromaVectorStore) -> None:
    assert _retriever(store).search("zzzzq") == []


# --------------------------------------------------------------------------- #
# top_k & collection
# --------------------------------------------------------------------------- #
def test_respects_top_k(store: ChromaVectorStore) -> None:
    results = _retriever(store).search("brown", top_k=1)
    assert [result.id for result in results] == ["r2"]


def test_uses_configured_default_top_k(store: ChromaVectorStore) -> None:
    results = _retriever(store, default_top_k=1).search("brown")
    assert len(results) == 1


def test_missing_collection_raises_not_found(store: ChromaVectorStore) -> None:
    with pytest.raises(NotFoundError):
        _retriever(store).search("brown", collection="nope")


def test_empty_query_raises_validation(store: ChromaVectorStore) -> None:
    with pytest.raises(ValidationError):
        _retriever(store).search("   ")


def test_zero_top_k_raises_validation(store: ChromaVectorStore) -> None:
    with pytest.raises(ValidationError):
        _retriever(store).search("brown", top_k=0)


# --------------------------------------------------------------------------- #
# Metadata filters
# --------------------------------------------------------------------------- #
def test_where_equality_narrows_corpus(store: ChromaVectorStore) -> None:
    results = _retriever(store).search("brown", where=MetadataFilter({"page": 1}))
    assert [result.id for result in results] == ["r0"]


def test_where_operator_narrows_corpus(store: ChromaVectorStore) -> None:
    results = _retriever(store).search("brown", where=MetadataFilter({"page": {"$gt": 2}}))
    assert [result.id for result in results] == ["r2"]


def test_where_or_combinator_narrows_corpus(store: ChromaVectorStore) -> None:
    where = MetadataFilter({"$or": [{"page": 1}, {"page": 3}]})
    results = _retriever(store).search("brown", where=where)
    assert sorted(result.id for result in results) == ["r0", "r2"]


# --------------------------------------------------------------------------- #
# Freshness & facade
# --------------------------------------------------------------------------- #
def test_index_refreshes_after_ingestion() -> None:
    store_ = _store_with(_records())
    retriever = _retriever(store_)
    assert sorted(result.id for result in retriever.search("brown")) == ["r0", "r2"]

    store_.add(COLLECTION, [
        VectorRecord(id="r4", vector=[1, 0, 0, 0], text="a brand new brown entry", metadata={"page": 5}),
    ])
    results = retriever.search("brown")
    assert sorted(result.id for result in results) == ["r0", "r2", "r4"]


def test_facade_dispatches_to_bm25_mode(store: ChromaVectorStore) -> None:
    facade = Retriever(
        _settings(retrieval_mode="bm25"),
        structlog.get_logger("test_bm25"),
        store=store,
    )
    results = facade.search("semantically")
    assert [result.id for result in results] == ["r3"]
