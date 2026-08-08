"""FastAPI dependency-injection providers.

Routes depend on these functions rather than constructing services directly,
which keeps wiring explicit and lets tests override any provider via
``app.dependency_overrides``. Every provider is cached so the app holds exactly
one instance of each service; heavy/model-backed services stay lazy — a cached
provider only *constructs* the lightweight wrapper, never the model.

Services are deliberately built here (not in the route modules) so routes stay
thin and the composition is testable in one place.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

import structlog
from fastapi import Depends, Header

from app.auth.service import AuthService
from app.chat.guardrails import Guardrails
from app.chat.memory import ChatMemory
from app.chat.service import ChatService
from app.config.settings import get_settings
from app.core.embeddings import EmbeddingService
from app.core.llm import LLMService
from app.database.connection import Database
from app.ingestion.indexing import IndexingService
from app.retrieval.retriever import Retriever
from app.vectorstore import ChromaVectorStore, VectorStore

__all__ = [
    "get_auth_service",
    "get_chat_memory",
    "get_chat_service",
    "get_current_user",
    "get_database",
    "get_embedder",
    "get_guardrails",
    "get_indexing_service",
    "get_llm",
    "get_logger",
    "get_retriever",
    "get_settings",
    "get_vector_store",
]


def get_logger() -> structlog.typing.FilteringBoundLogger:
    """Return a structured logger bound with the application name."""
    return structlog.get_logger("app")


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return the singleton vector store (Chroma)."""
    settings = get_settings()
    return ChromaVectorStore(settings, get_logger())


@lru_cache(maxsize=1)
def get_embedder() -> EmbeddingService:
    """Return the singleton embedding service (model loaded lazily)."""
    settings = get_settings()
    return EmbeddingService(settings, get_logger())


@lru_cache(maxsize=1)
def get_indexing_service() -> IndexingService:
    """Return the singleton indexing service for the documents API."""
    settings = get_settings()
    return IndexingService(
        settings,
        get_logger(),
        embedder=get_embedder(),
        store=get_vector_store(),
    )


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Return the singleton retrieval facade."""
    settings = get_settings()
    return Retriever(
        settings,
        get_logger(),
        embedder=get_embedder(),
        store=get_vector_store(),
    )


@lru_cache(maxsize=1)
def get_guardrails() -> Guardrails:
    """Return the singleton guardrail policy."""
    settings = get_settings()
    return Guardrails(settings, get_logger())


@lru_cache(maxsize=1)
def get_llm() -> LLMService:
    """Return the singleton LLM client."""
    settings = get_settings()
    return LLMService(settings, get_logger())


@lru_cache(maxsize=1)
def get_database() -> Database:
    """Return the singleton SQLite database, schema ensured."""
    settings = get_settings()
    database = Database(settings, get_logger())
    database.init_schema()
    return database


@lru_cache(maxsize=1)
def get_chat_memory() -> ChatMemory:
    """Return the singleton chat memory backed by the database."""
    return ChatMemory(get_database(), get_logger())


@lru_cache(maxsize=1)
def get_chat_service() -> ChatService:
    """Return the singleton chat orchestration service."""
    settings = get_settings()
    return ChatService(
        settings,
        get_logger(),
        retriever=get_retriever(),
        llm=get_llm(),
        guardrails=get_guardrails(),
        database=get_database(),
    )


@lru_cache(maxsize=1)
def get_auth_service() -> AuthService:
    """Return the singleton authentication service (seeds the account)."""
    settings = get_settings()
    return AuthService(settings, get_logger(), database=get_database())


def get_current_user(
    service: AuthService = Depends(get_auth_service),
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    """Resolve the ``Authorization`` header to an authenticated username."""
    return service.get_current_user(authorization)
