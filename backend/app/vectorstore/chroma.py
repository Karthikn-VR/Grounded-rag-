"""ChromaDB-backed vector store.

Implements :class:`VectorStore` on top of ``chromadb``. Collections are created
in cosine space to match the normalized embeddings produced upstream, and
metadata is sanitized to the primitive values Chroma can index. The Chroma
client is constructed through an injectable factory so tests can use an
in-memory :class:`EphemeralClient` while production uses a persistent client.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import chromadb
import structlog

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, NotFoundError, ValidationError
from app.vectorstore.interface import (
    MetadataFilter,
    VectorRecord,
    VectorSearchResult,
    VectorStore,
)
from app.vectorstore.utils import sanitize_metadata, validate_dimension

__all__ = ["ChromaVectorStore"]

# Chroma raises either of these for a dimension mismatch.
_DIMENSION_ERRORS = (
    chromadb.errors.InvalidArgumentError,
    chromadb.errors.InvalidDimensionException,
)

_CHROMA_METADATA_KEY = "dimension"


def _persistent_client(settings: Settings) -> Any:
    """Build the production Chroma client rooted at the configured directory."""
    return chromadb.PersistentClient(
        path=settings.chroma_dir,
        settings=chromadb.config.Settings(anonymized_telemetry=False),
    )


class ChromaVectorStore(VectorStore):
    """ChromaDB implementation of the vector store contract."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._client_factory = client_factory or (lambda: _persistent_client(settings))
        self._client: Any | None = None
        self._collections: dict[str, Any] = {}
        self._dimensions: dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # Client & collections
    # ------------------------------------------------------------------ #
    def _get_client(self) -> Any:
        """Return the cached Chroma client, creating it on first use."""
        if self._client is None:
            try:
                self._client = self._client_factory()
            except Exception as exc:
                raise ExternalServiceError(
                    detail=f"Could not initialize the vector store: {exc}"
                ) from exc
        return self._client

    def ensure_collection(self, name: str, dimension: int) -> None:
        """Create the collection if absent, recording the vector dimension."""
        if name in self._collections:
            return
        try:
            collection = self._get_client().get_or_create_collection(
                name,
                metadata={
                    "hnsw:space": self._settings.chroma_distance,
                    _CHROMA_METADATA_KEY: str(dimension),
                },
            )
        except Exception as exc:
            raise ExternalServiceError(detail=f"Could not create collection {name!r}: {exc}") from exc
        self._collections[name] = collection
        self._dimensions[name] = dimension
        self._logger.info(
            "collection_ensured",
            collection=name,
            dimension=dimension,
            distance=self._settings.chroma_distance,
        )

    def _collection(self, name: str) -> Any:
        """Return the cached collection, falling back to an existing one on disk."""
        if name not in self._collections:
            try:
                self._collections[name] = self._get_client().get_collection(name)
            except chromadb.errors.NotFoundError:
                raise NotFoundError(detail=f"Collection {name!r} does not exist.") from None
        return self._collections[name]

    def _dimension(self, name: str) -> int:
        """Return the recorded vector dimension for a collection."""
        if name not in self._dimensions:
            metadata = self._collection(name).metadata or {}
            try:
                self._dimensions[name] = int(metadata.get(_CHROMA_METADATA_KEY, 0))
            except (TypeError, ValueError):
                self._dimensions[name] = 0
        return self._dimensions[name]

    # ------------------------------------------------------------------ #
    # Mutations
    # ------------------------------------------------------------------ #
    def add(self, name: str, records: list[VectorRecord]) -> None:
        """Insert new records into the collection."""
        self._write(name, records, operation="add")

    def upsert(self, name: str, records: list[VectorRecord]) -> None:
        """Insert or update records by id."""
        self._write(name, records, operation="upsert")

    def update(self, name: str, records: list[VectorRecord]) -> None:
        """Update existing records by id."""
        self._write(name, records, operation="update")

    def _write(self, name: str, records: list[VectorRecord], *, operation: str) -> None:
        if not records:
            return
        collection = self._collection(name)
        validate_dimension([record.vector for record in records], self._dimension(name))
        try:
            getattr(collection, operation)(
                ids=[record.id for record in records],
                embeddings=[record.vector for record in records],
                documents=[record.text for record in records],
                metadatas=[sanitize_metadata(record.metadata) for record in records],
            )
        except _DIMENSION_ERRORS as exc:
            raise ValidationError(detail=f"Vector dimension mismatch: {exc}") from exc
        except Exception as exc:
            raise ExternalServiceError(
                detail=f"Vector store {operation} failed: {exc}"
            ) from exc

    def delete(
        self,
        name: str,
        *,
        ids: list[str] | None = None,
        where: MetadataFilter | None = None,
    ) -> None:
        """Delete records by id, by filter, or both."""
        collection = self._collection(name)
        kwargs: dict[str, Any] = {}
        if ids:
            kwargs["ids"] = ids
        if where:
            kwargs["where"] = dict(where)
        if not kwargs:
            raise ValidationError(detail="delete requires at least one of ids or where.")
        try:
            collection.delete(**kwargs)
        except Exception as exc:
            raise ExternalServiceError(detail=f"Vector store delete failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Reads
    # ------------------------------------------------------------------ #
    def get(
        self,
        name: str,
        ids: list[str],
        *,
        include_vectors: bool = False,
    ) -> list[VectorRecord]:
        """Return the stored records for the given ids (existing ones only)."""
        if not ids:
            return []
        collection = self._collection(name)
        include = ["documents", "metadatas"]
        if include_vectors:
            include.append("embeddings")
        try:
            result = collection.get(ids=ids, include=include)
        except Exception as exc:
            raise ExternalServiceError(detail=f"Vector store get failed: {exc}") from exc

        embeddings = result.get("embeddings", [])
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])
        records: list[VectorRecord] = []
        for index, record_id in enumerate(result.get("ids", [])):
            vector = embeddings[index] if include_vectors and index < len(embeddings) else []
            records.append(
                VectorRecord(
                    id=record_id,
                    # Chroma returns numpy values; coerce to plain floats so the
                    # record serializes cleanly to JSON downstream.
                    vector=[float(value) for value in vector] if vector is not None else [],
                    text=documents[index] or "",
                    metadata=metadatas[index] or {},
                )
            )
        return records

    def get_all(self, name: str) -> list[VectorRecord]:
        """Return every record in the collection, without vectors."""
        collection = self._collection(name)
        try:
            result = collection.get(include=["documents", "metadatas"])
        except Exception as exc:
            raise ExternalServiceError(detail=f"Vector store get_all failed: {exc}") from exc
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])
        return [
            VectorRecord(id=record_id, text=document or "", metadata=metadata or {})
            for record_id, document, metadata in zip(result.get("ids", []), documents, metadatas, strict=True)
        ]

    def search(
        self,
        name: str,
        query_vector: list[float],
        top_k: int,
        *,
        where: MetadataFilter | None = None,
    ) -> list[VectorSearchResult]:
        """Return the ``top_k`` most similar records, highest score first."""
        if top_k <= 0:
            return []
        collection = self._collection(name)
        validate_dimension([query_vector], self._dimension(name))
        try:
            result = collection.query(
                query_embeddings=[query_vector],
                n_results=top_k,
                where=dict(where) if where is not None else None,
            )
        except _DIMENSION_ERRORS as exc:
            raise ValidationError(detail=f"Vector dimension mismatch: {exc}") from exc
        except Exception as exc:
            raise ExternalServiceError(detail=f"Vector store search failed: {exc}") from exc

        ids = result.get("ids", [[]])[0]
        if not ids:
            return []
        distances = result.get("distances", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        return [
            VectorSearchResult(
                id=record_id,
                score=round(1.0 - float(distance), 6),
                text=document or "",
                metadata=metadata or {},
            )
            for record_id, distance, document, metadata in zip(ids, distances, documents, metadatas, strict=True)
        ]

    def count(self, name: str) -> int:
        """Return the number of records in the collection."""
        return int(self._collection(name).count())
