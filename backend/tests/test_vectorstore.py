"""Phase 5 — vector store tests.

Runs against a real ChromaDB instance, but an in-memory :class:`EphemeralClient`
so the suite is hermetic (no disk, no server, no network).
"""

from __future__ import annotations

import chromadb
import pytest
import structlog

from app.config.settings import get_settings
from app.core.exceptions import NotFoundError, ValidationError
from app.vectorstore import ChromaVectorStore, MetadataFilter, VectorRecord
from app.vectorstore.utils import sanitize_metadata

COLLECTION = "docs"
DIMENSION = 4


def _store() -> ChromaVectorStore:
    # chromadb's System is a process-level singleton, so every EphemeralClient
    # shares one store. Reset it so each test starts from a clean slate.
    client = chromadb.EphemeralClient(
        settings=chromadb.config.Settings(allow_reset=True)
    )
    client.reset()
    return ChromaVectorStore(
        get_settings(),
        structlog.get_logger("test_vectorstore"),
        client_factory=lambda: client,
    )


def _records(count: int = 3, *, start: int = 0) -> list[VectorRecord]:
    """One-hot vectors so record ``i`` is the exact match for axis ``i``."""
    return [
        VectorRecord(
            id=f"r{index}",
            vector=[float(index == axis) for axis in range(DIMENSION)],
            text=f"record {index}",
            metadata={"page": index},
        )
        for index in range(start, start + count)
    ]


@pytest.fixture
def store() -> ChromaVectorStore:
    store_ = _store()
    store_.ensure_collection(COLLECTION, DIMENSION)
    return store_


# --------------------------------------------------------------------------- #
# Collections
# --------------------------------------------------------------------------- #
def test_ensure_collection_is_idempotent() -> None:
    store_ = _store()
    store_.ensure_collection(COLLECTION, DIMENSION)
    store_.ensure_collection(COLLECTION, DIMENSION)  # must not raise
    assert store_.count(COLLECTION) == 0


# --------------------------------------------------------------------------- #
# Add & get
# --------------------------------------------------------------------------- #
def test_add_and_get_round_trip(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    got = store.get(COLLECTION, ["r0", "r1"])
    assert [(record.id, record.text) for record in got] == [("r0", "record 0"), ("r1", "record 1")]
    assert got[0].metadata == {"page": 0}


def test_get_with_vectors_returns_plain_floats(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    (record,) = store.get(COLLECTION, ["r0"], include_vectors=True)
    assert record.vector == [1.0, 0.0, 0.0, 0.0]
    assert all(isinstance(value, float) for value in record.vector)


def test_get_unknown_ids_returns_existing_only(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    got = store.get(COLLECTION, ["r0", "missing"])
    assert [record.id for record in got] == ["r0"]


def test_get_all_returns_every_record_without_vectors(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    records = store.get_all(COLLECTION)
    assert sorted(record.id for record in records) == ["r0", "r1", "r2"]
    assert [record.text for record in records] == ["record 0", "record 1", "record 2"]
    assert all(record.vector == [] for record in records)


def test_get_all_empty_collection(store: ChromaVectorStore) -> None:
    assert store.get_all(COLLECTION) == []


def test_get_all_missing_collection_raises_not_found() -> None:
    with pytest.raises(NotFoundError):
        _store().get_all("nope")


def test_add_empty_records_is_noop(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, [])
    assert store.count(COLLECTION) == 0


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
def test_search_ranks_exact_match_first(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    results = store.search(COLLECTION, [0.0, 1.0, 0.0, 0.0], top_k=3)
    assert [result.id for result in results] == ["r1", "r0", "r2"]
    assert results[0].score == pytest.approx(1.0)


def test_search_scores_are_cosine_similarity(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    results = store.search(COLLECTION, [1.0, 0.0, 0.0, 0.0], top_k=3)
    # Exact match -> 1.0; orthogonal vectors -> 0.0 (cosine distance 1).
    assert [result.score for result in results] == pytest.approx([1.0, 0.0, 0.0])


def test_search_respects_top_k(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records(count=5))
    results = store.search(COLLECTION, [1.0, 0.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2


def test_search_zero_top_k_returns_empty(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    assert store.search(COLLECTION, [1.0, 0.0, 0.0, 0.0], top_k=0) == []


# --------------------------------------------------------------------------- #
# Metadata filters
# --------------------------------------------------------------------------- #
def test_search_filters_by_equality(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    results = store.search(
        COLLECTION, [0.0, 1.0, 0.0, 0.0], top_k=3, where=MetadataFilter({"page": 2})
    )
    assert [result.id for result in results] == ["r2"]


def test_search_filters_by_operator(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    results = store.search(
        COLLECTION, [1.0, 0.0, 0.0, 0.0], top_k=3, where=MetadataFilter({"page": {"$gt": 0}})
    )
    assert sorted(result.id for result in results) == ["r1", "r2"]


# --------------------------------------------------------------------------- #
# Delete
# --------------------------------------------------------------------------- #
def test_delete_by_ids(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    store.delete(COLLECTION, ids=["r0"])
    assert store.count(COLLECTION) == 2
    assert store.get(COLLECTION, ["r0"]) == []


def test_delete_by_where(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    store.delete(COLLECTION, where=MetadataFilter({"page": 1}))
    assert sorted(record.id for record in store.get(COLLECTION, ["r0", "r1", "r2"])) == ["r0", "r2"]


def test_delete_requires_ids_or_where(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    with pytest.raises(ValidationError):
        store.delete(COLLECTION)


# --------------------------------------------------------------------------- #
# Update & upsert
# --------------------------------------------------------------------------- #
def test_update_replaces_record(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    store.update(COLLECTION, [VectorRecord(id="r0", vector=[1.0, 0.0, 0.0, 0.0], text="updated", metadata={"page": 9})])
    (record,) = store.get(COLLECTION, ["r0"])
    assert record.text == "updated"
    assert record.metadata == {"page": 9}


def test_upsert_inserts_and_updates(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, _records())
    store.upsert(COLLECTION, [
        VectorRecord(id="r0", vector=[1.0, 0.0, 0.0, 0.0], text="r0 again", metadata={"page": 0}),
        VectorRecord(id="r9", vector=[0.0, 0.0, 0.0, 1.0], text="r9 new", metadata={"page": 9}),
    ])
    assert store.count(COLLECTION) == 4
    assert store.get(COLLECTION, ["r0"])[0].text == "r0 again"
    assert store.get(COLLECTION, ["r9"])[0].text == "r9 new"


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
def test_add_dimension_mismatch_raises(store: ChromaVectorStore) -> None:
    with pytest.raises(ValidationError):
        store.add(COLLECTION, [VectorRecord(id="bad", vector=[1.0, 0.0], text="bad", metadata={})])


def test_search_dimension_mismatch_raises(store: ChromaVectorStore) -> None:
    with pytest.raises(ValidationError):
        store.search(COLLECTION, [1.0, 0.0], top_k=1)


def test_missing_collection_raises_not_found() -> None:
    store_ = _store()
    with pytest.raises(NotFoundError):
        store_.count("nope")


# --------------------------------------------------------------------------- #
# Sanitizer
# --------------------------------------------------------------------------- #
def test_sanitize_metadata_drops_non_primitives() -> None:
    original = {"page": 1, "title": "ok", "author": None, "nested": {"a": 1}, "tags": ["x"]}
    cleaned = sanitize_metadata(original)
    assert cleaned == {"page": 1, "title": "ok"}
    assert original["author"] is None  # caller's dict is not mutated


def test_sanitize_metadata_empty() -> None:
    assert sanitize_metadata(None) == {}
    assert sanitize_metadata({}) == {}


def test_add_sanitizes_metadata(store: ChromaVectorStore) -> None:
    store.add(COLLECTION, [
        VectorRecord(id="r0", vector=[1.0, 0.0, 0.0, 0.0], text="x", metadata={"page": 1, "bad": None}),
    ])
    (record,) = store.get(COLLECTION, ["r0"])
    assert record.metadata == {"page": 1}


# --------------------------------------------------------------------------- #
# Integration
# --------------------------------------------------------------------------- #
def test_integration_chunk_embed_store_search() -> None:
    from app.core.embeddings import (  # noqa: PLC0415 - lazy import for integration test
        EmbeddingService,
    )
    from app.ingestion.chunker import (  # noqa: PLC0415 - lazy import for integration test
        Chunker,
    )
    from app.ingestion.pipeline import (  # noqa: PLC0415 - lazy import for integration test
        IngestionPipeline,
    )

    class FakeModel:
        def encode(self, sentences, *, batch_size, normalize_embeddings, show_progress_bar):
            return [
                [float((sum(ord(char) for char in sentence) + index) % 100) / 100 for index in range(DIMENSION)]
                for sentence in sentences
            ]

    settings = get_settings()
    log = structlog.get_logger("test_vectorstore")
    document = IngestionPipeline(settings, log).ingest_bytes(
        "guide.md",
        b"# Guide\n\nFirst section about installation.\n\n## Detail\n\nSecond section about configuration.",
    )
    chunks = Chunker(settings, log).chunk(document)
    embeddings = EmbeddingService(settings, log, model_factory=lambda _name: FakeModel()).embed_many(
        [chunk.text for chunk in chunks]
    )

    store_ = _store()
    store_.ensure_collection("integration", DIMENSION)
    store_.add(
        "integration",
        [
            VectorRecord(id=chunk.id, vector=vector, text=chunk.text, metadata={"document_id": chunk.document_id})
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ],
    )

    query = embeddings[0]
    results = store_.search("integration", query, top_k=1)
    assert results
    assert results[0].id == chunks[0].id
    assert results[0].score == pytest.approx(1.0)
