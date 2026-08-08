"""Phase 15 — API routes + DI tests.

End-to-end through the FastAPI TestClient with every service dependency
overridden by a deterministic fake, so the whole suite runs with no network and
no models. The documents tests exercise the *real* ingestion pipeline against a
fake embedder + in-memory vector store; search and chat use canned retrieval and
an in-memory SQLite database. Every protected route authenticates with a token
issued by a test :class:`AuthService` (fast PBKDF2 iterations).
"""

from __future__ import annotations

from typing import ClassVar

import pytest
import structlog
from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_auth_service,
    get_chat_service,
    get_guardrails,
    get_indexing_service,
    get_retriever,
)
from app.auth.service import AuthService
from app.chat.guardrails import Guardrails
from app.chat.service import ChatService
from app.config.settings import Settings
from app.core.llm import LLMResponse
from app.core.prompts import PromptBuilder
from app.database.connection import Database
from app.ingestion.indexing import IndexingService
from app.main import create_app
from app.retrieval.utils import matches_filter
from app.vectorstore import VectorRecord, VectorSearchResult

API = "/api/v1"


def _logger() -> structlog.typing.FilteringBoundLogger:
    return structlog.get_logger("test_api")


@pytest.fixture
def app_client():
    app = create_app()
    with TestClient(app) as client:
        yield app, client


# --------------------------------------------------------------------------- #
# Auth helper
# --------------------------------------------------------------------------- #
def _auth_service(tmp_path) -> AuthService:
    settings = Settings(
        secret_key="test-secret",
        auth_username="admin",
        auth_password="hunter2",
        auth_pbkdf2_iterations=1000,
        database_path=str(tmp_path / "auth.db"),
    )
    return AuthService(settings, _logger(), iterations=1000)


def _auth_override(app, tmp_path) -> dict[str, str]:
    """Wire a test auth service and return headers carrying a valid token."""
    auth = _auth_service(tmp_path)
    app.dependency_overrides[get_auth_service] = lambda: auth
    return {"Authorization": f"Bearer {auth.issue_token('admin').access_token}"}


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class _FakeVectorStore:
    """In-memory stand-in for the Chroma vector store."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], VectorRecord] = {}

    def ensure_collection(self, name: str, dimension: int) -> None:
        pass

    def add(self, name: str, records: list[VectorRecord]) -> None:
        for record in records:
            self._records[(name, record.id)] = record

    def upsert(self, name: str, records: list[VectorRecord]) -> None:
        self.add(name, records)

    def update(self, name: str, records: list[VectorRecord]) -> None:
        self.add(name, records)

    def get(self, name: str, ids: list[str], *, include_vectors: bool = False) -> list[VectorRecord]:
        return [self._records[(name, i)] for i in ids if (name, i) in self._records]

    def get_all(self, name: str) -> list[VectorRecord]:
        return [record for (collection, _), record in self._records.items() if collection == name]

    def delete(self, name: str, *, ids: list[str] | None = None, where: dict | None = None) -> None:
        for key in [key for key in self._records if key[0] == name]:
            record = self._records[key]
            if ids and key[1] not in ids:
                continue
            if where and not matches_filter(record.metadata, where):
                continue
            del self._records[key]

    def search(self, name: str, query_vector: list[float], top_k: int, *, where: dict | None = None) -> list[VectorSearchResult]:
        return []

    def count(self, name: str) -> int:
        return sum(1 for (collection, _) in self._records if collection == name)


class _FakeEmbedder:
    """Returns fixed-dimension vectors without touching any model."""

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 8 for _ in texts]

    def embed_one(self, text: str) -> list[float]:
        return [0.1] * 8


class _FakeRetriever:
    def __init__(self, results: list[VectorSearchResult] | None = None) -> None:
        self.results = results or []
        self.calls: list[str] = []

    supported_modes: ClassVar[list[str]] = ["fake"]

    def search(self, query: str, *, top_k=None, collection=None, where=None) -> list[VectorSearchResult]:
        self.calls.append(query)
        return list(self.results)


class _FakeTokenizer:
    def count_tokens(self, text: str) -> int:
        return len(text)


class _FakeLLM:
    def __init__(self, reply: str = "See [1] for details.", model: str = "fake-model") -> None:
        self.reply = reply
        self.model = model

    async def chat(self, messages: list, *, model=None, temperature=None) -> LLMResponse:
        return LLMResponse(text=self.reply, model=model or self.model)

    async def chat_stream(self, messages: list, *, model=None, temperature=None):
        for i in range(0, len(self.reply), 4):
            yield self.reply[i : i + 4]


def _real_indexer(tmp_path, **overrides: object) -> tuple[IndexingService, _FakeVectorStore]:
    """Real ingestion pipeline over a fake embedder + in-memory store."""
    settings = Settings(
        uploads_dir=str(tmp_path / "uploads"),
        database_path=str(tmp_path / "rag.db"),
        vector_collection="test_docs",
        **overrides,
    )
    store = _FakeVectorStore()
    indexer = IndexingService(settings, _logger(), embedder=_FakeEmbedder(), store=store)
    return indexer, store


def _chat_service(tmp_path) -> ChatService:
    """ChatService over an in-memory DB, fake retrieval, and fake LLM."""
    settings = Settings(
        uploads_dir=str(tmp_path / "uploads"),
        database_path=str(tmp_path / "rag.db"),
    )
    database = Database(settings, _logger(), path=settings.database_path)
    database.init_schema()
    chunk = VectorSearchResult(
        id="c0",
        score=0.9,
        text="Alpha explains the setup.",
        metadata={"document_id": "doc-1", "source_name": "guide.md", "page": 1},
    )
    return ChatService(
        settings,
        _logger(),
        retriever=_FakeRetriever([chunk]),
        prompt_builder=PromptBuilder(settings, _logger(), tokenizer=_FakeTokenizer()),
        llm=_FakeLLM(),
        guardrails=Guardrails(settings, _logger()),
        database=database,
    )


# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #
def test_health_returns_ok(app_client) -> None:
    _app, client = app_client
    response = client.get(f"{API}/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["service"]


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
def test_upload_list_delete_roundtrip(app_client, tmp_path) -> None:
    app, client = app_client
    headers = _auth_override(app, tmp_path)
    indexer, _store = _real_indexer(tmp_path)
    app.dependency_overrides[get_indexing_service] = lambda: indexer

    uploaded = client.post(
        f"{API}/documents",
        files={"file": ("sample.txt", b"Alpha explains the setup.\nBeta covers configuration.", "text/plain")},
        headers=headers,
    )
    assert uploaded.status_code == 202
    document_id = uploaded.json()["document_id"]

    listing = client.get(f"{API}/documents", headers=headers)
    assert listing.status_code == 200
    documents = listing.json()
    assert len(documents) == 1
    assert documents[0]["source_name"] == "sample.txt"
    assert documents[0]["chunk_count"] >= 1

    deleted = client.delete(f"{API}/documents/{document_id}", headers=headers)
    assert deleted.status_code == 204
    assert client.get(f"{API}/documents", headers=headers).json() == []


def test_upload_unsupported_extension(app_client, tmp_path) -> None:
    app, client = app_client
    headers = _auth_override(app, tmp_path)
    indexer, _store = _real_indexer(tmp_path)
    app.dependency_overrides[get_indexing_service] = lambda: indexer

    response = client.post(
        f"{API}/documents",
        files={"file": ("evil.exe", b"MZ this is not a document", "application/octet-stream")},
        headers=headers,
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_format"


def test_upload_oversized_is_rejected(app_client, tmp_path) -> None:
    app, client = app_client
    headers = _auth_override(app, tmp_path)
    indexer, _store = _real_indexer(tmp_path, max_upload_bytes=10)
    app.dependency_overrides[get_indexing_service] = lambda: indexer

    response = client.post(
        f"{API}/documents",
        files={"file": ("big.txt", b"x" * 50, "text/plain")},
        headers=headers,
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


def test_delete_missing_document_returns_404(app_client, tmp_path) -> None:
    app, client = app_client
    headers = _auth_override(app, tmp_path)
    indexer, _store = _real_indexer(tmp_path)
    app.dependency_overrides[get_indexing_service] = lambda: indexer

    response = client.delete(f"{API}/documents/does-not-exist", headers=headers)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
def test_search_returns_ranked_results(app_client, tmp_path) -> None:
    app, client = app_client
    headers = _auth_override(app, tmp_path)
    app.dependency_overrides[get_retriever] = lambda: _FakeRetriever(
        [
            VectorSearchResult(
                id="c1",
                score=0.8,
                text="Alpha explains the setup.",
                metadata={"document_id": "doc-1", "source_name": "guide.md", "page": 1},
            )
        ]
    )

    response = client.post(f"{API}/search", json={"query": "setup", "top_k": 3}, headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "setup"
    assert body["results"][0]["id"] == "c1"
    assert body["results"][0]["metadata"]["document_id"] == "doc-1"


def test_search_injection_query_is_blocked(app_client, tmp_path) -> None:
    app, client = app_client
    headers = _auth_override(app, tmp_path)
    app.dependency_overrides[get_guardrails] = lambda: Guardrails(Settings(max_input_chars=5), _logger())

    response = client.post(
        f"{API}/search",
        json={"query": "a query far longer than the cap allows"},
        headers=headers,
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "guardrail_blocked"


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #
def test_chat_returns_grounded_answer(app_client, tmp_path) -> None:
    app, client = app_client
    headers = _auth_override(app, tmp_path)
    service = _chat_service(tmp_path)
    app.dependency_overrides[get_chat_service] = lambda: service

    response = client.post(
        f"{API}/chat",
        json={"query": "What is the setup?", "top_k": 2},
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"]
    assert body["response"]["answer"] == "See [1] for details."
    assert body["response"]["citations"][0]["document_id"] == "doc-1"
    assert body["response"]["model"] == "fake-model"


def test_chat_stream_emits_sse_frames(app_client, tmp_path) -> None:
    app, client = app_client
    headers = _auth_override(app, tmp_path)
    service = _chat_service(tmp_path)
    app.dependency_overrides[get_chat_service] = lambda: service

    response = client.post(
        f"{API}/chat/stream",
        json={"query": "What is the setup?"},
        headers=headers,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    text = response.text
    assert '"type": "session"' in text
    assert '"type": "delta"' in text
    assert '"type": "done"' in text
    assert '"answer": "See [1] for details."' in text
