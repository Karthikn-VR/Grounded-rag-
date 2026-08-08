"""Phase 4 — embedding service tests.

A deterministic :class:`_FakeModel` stands in for sentence-transformers so the
suite runs without torch or network access. The fake records every encode call
(batch contents, batch size, normalization flag), which lets the tests verify
batching, caching, and lazy-loading behavior directly.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import structlog

from app.config.settings import Settings, get_settings
from app.core.embeddings import EmbeddingModel, EmbeddingService
from app.core.exceptions import ExternalServiceError, ValidationError


class _FakeModel:
    """Deterministic, order-distinct encoder that simulates internal batching."""

    def __init__(self, name: str = "fake", dim: int = 384) -> None:
        self.name = name
        self.dim = dim
        self.raise_on_encode = False
        # Every request the service makes, plus the batches the model processes.
        self.calls: list[tuple[list[str], int, bool]] = []
        self.batches: list[list[str]] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> list[list[float]]:
        if self.raise_on_encode:
            raise RuntimeError("encode exploded")
        self.calls.append((list(sentences), batch_size, normalize_embeddings))
        vectors: list[list[float]] = []
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start : start + batch_size]
            self.batches.append(list(batch))
            for local, text in enumerate(batch):
                seed = sum(ord(char) for char in text) + start + local
                vectors.append([float((seed * (i + 1)) % 255) / 255 for i in range(self.dim)])
        return vectors


class _CaptureLogger:
    """Minimal logger stub recording events for assertions."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def info(self, event: str, **kwargs: Any) -> None:
        self.events.append({"event": event, **kwargs})

    def warning(self, event: str, **kwargs: Any) -> None:
        self.events.append({"event": event, **kwargs})


def _service(
    settings: Settings | None = None,
    model: _FakeModel | None = None,
    factory: Callable[[str], EmbeddingModel] | None = None,
) -> EmbeddingService:
    if factory is None and model is not None:
        def factory(_name: str) -> EmbeddingModel:
            return model
    return EmbeddingService(
        settings or get_settings(),
        structlog.get_logger("test_embeddings"),
        model_factory=factory,
    )


# --------------------------------------------------------------------------- #
# Basic encoding
# --------------------------------------------------------------------------- #
def test_embed_one_returns_vector() -> None:
    service = _service(model=_FakeModel())
    vector = service.embed_one("hello world")
    assert isinstance(vector, list)
    assert all(isinstance(value, float) for value in vector)
    assert len(vector) == 384


def test_embed_many_preserves_order() -> None:
    service = _service(model=_FakeModel())
    texts = ["alpha", "beta", "gamma"]
    vectors = service.embed_many(texts)
    assert len(vectors) == 3
    assert vectors[0] == service.embed_one("alpha")
    assert vectors[1] != vectors[0]


def test_embed_many_empty_list() -> None:
    service = _service(model=_FakeModel())
    assert service.embed_many([]) == []


# --------------------------------------------------------------------------- #
# Lazy loading
# --------------------------------------------------------------------------- #
def test_model_loaded_lazily_on_first_embed() -> None:
    calls: list[str] = []

    def factory(name: str) -> EmbeddingModel:
        calls.append(name)
        return _FakeModel()
    service = _service(factory=factory)
    assert calls == []  # constructing the service must not load a model
    service.embed_one("x")
    assert calls == [get_settings().embedding_model]


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #
def test_batches_respect_batch_size() -> None:
    model = _FakeModel()
    settings = Settings(embedding_batch_size=2)
    service = _service(settings, model=model)
    service.embed_many(["one", "two", "three", "four", "five"])
    # One request with the configured batch size, which the model applies
    # internally when processing.
    assert model.calls == [(["one", "two", "three", "four", "five"], 2, True)]
    assert model.batches == [["one", "two"], ["three", "four"], ["five"]]
    assert all(len(batch) <= 2 for batch in model.batches)


# --------------------------------------------------------------------------- #
# Caching
# --------------------------------------------------------------------------- #
def test_repeated_text_served_from_cache() -> None:
    model = _FakeModel()
    service = _service(model=model)
    service.embed_many(["a", "b", "c"])
    service.embed_many(["b", "d"])  # "b" cached; only "d" needs encoding
    assert len(model.calls) == 2
    assert model.calls[1][0] == ["d"]


def test_cache_evicts_least_recently_used() -> None:
    model = _FakeModel()
    settings = Settings(embedding_cache_size=1)
    service = _service(settings, model=model)
    service.embed_many(["a"])  # encode a
    service.embed_many(["b"])  # encode b, evicts a
    service.embed_many(["a"])  # a was evicted -> encode again
    assert len(model.calls) == 3


def test_cache_respects_configured_limits() -> None:
    model = _FakeModel()
    settings = Settings(embedding_cache_size=2)
    service = _service(settings, model=model)
    service.embed_many(["a", "b", "c", "d"])
    assert len(model.calls) == 1  # one batch, no eviction during it
    assert len(service._cache) == 2  # capped at cache_size
    assert list(service._cache) == ["c", "d"]


# --------------------------------------------------------------------------- #
# Model interaction
# --------------------------------------------------------------------------- #
def test_normalization_flag_forwarded() -> None:
    model = _FakeModel()
    settings = Settings(embedding_normalize=False)
    service = _service(settings, model=model)
    service.embed_one("x")
    assert model.calls[0][2] is False


# --------------------------------------------------------------------------- #
# Error handling
# --------------------------------------------------------------------------- #
def test_whitespace_text_rejected() -> None:
    service = _service(model=_FakeModel())
    with pytest.raises(ValidationError):
        service.embed_many(["   "])


def test_non_string_rejected() -> None:
    service = _service(model=_FakeModel())
    with pytest.raises(ValidationError):
        service.embed_many(["ok", 123])


def test_encode_failure_wrapped_as_external_error() -> None:
    model = _FakeModel()
    model.raise_on_encode = True
    service = _service(model=model)
    with pytest.raises(ExternalServiceError):
        service.embed_one("x")


def test_model_load_failure_wrapped_as_external_error() -> None:
    def broken_factory(_name: str) -> EmbeddingModel:
        raise RuntimeError("cannot download model")

    service = _service(factory=broken_factory)
    with pytest.raises(ExternalServiceError):
        service.embed_one("x")


def test_dimension_mismatch_logs_warning() -> None:
    capture = _CaptureLogger()
    service = EmbeddingService(
        get_settings(),
        capture,
        model_factory=lambda _name: _FakeModel(dim=8),
    )
    vectors = service.embed_many(["x"])
    assert vectors
    assert len(vectors[0]) == 8  # vectors still returned
    assert any(entry["event"] == "embedding_dimension_mismatch" for entry in capture.events)


# --------------------------------------------------------------------------- #
# Integration
# --------------------------------------------------------------------------- #
def test_chunks_embed_end_to_end() -> None:
    from app.ingestion.chunker import (  # noqa: PLC0415 - lazy import for integration test
        Chunker,
    )
    from app.ingestion.pipeline import (  # noqa: PLC0415 - lazy import for integration test
        IngestionPipeline,
    )

    settings = get_settings()
    log = structlog.get_logger("test_embeddings")
    document = IngestionPipeline(settings, log).ingest_bytes(
        "guide.md",
        b"# Guide\n\nOne paragraph here.\n\n## Detail\n\nAnother paragraph about details.",
    )
    chunks = Chunker(settings, log).chunk(document)
    assert len(chunks) > 1

    service = _service(model=_FakeModel(), settings=settings)
    vectors = service.embed_many([chunk.text for chunk in chunks])
    assert len(vectors) == len(chunks)
    assert all(len(vector) == 384 for vector in vectors)
