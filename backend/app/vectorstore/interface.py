"""Vector store contract.

:class:`VectorStore` is the abstraction the retrieval layer depends on; Chroma
and (later) Qdrant are concrete implementations. It operates on plain
:class:`VectorRecord` objects and returns :class:`VectorSearchResult` objects
whose ``score`` is a **similarity** — higher is better — so consumers never see
backend-specific distance semantics.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

__all__ = ["MetadataFilter", "VectorRecord", "VectorSearchResult", "VectorStore"]


class MetadataFilter(dict):
    """A backend-agnostic metadata filter expression.

    Concretely this maps to a Chroma ``where`` clause, e.g.
    ``{"document_id": "abc", "page": {"$gt": 1}}``.
    """


@dataclass(frozen=True)
class VectorRecord:
    """One stored vector with its text payload and searchable metadata.

    ``vector`` may be empty when the record was read back without embeddings
    (see :meth:`VectorStore.get`).
    """

    id: str
    vector: list[float] = field(default_factory=list)
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VectorSearchResult:
    """A vector matched during search, with a similarity score in ``[0, 1]``."""

    id: str
    score: float
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore(ABC):
    """Persists vectors and serves similarity search."""

    @abstractmethod
    def ensure_collection(self, name: str, dimension: int) -> None:
        """Create the collection if absent, recording the vector dimension."""

    @abstractmethod
    def add(self, name: str, records: list[VectorRecord]) -> None:
        """Insert new records into the collection."""

    @abstractmethod
    def upsert(self, name: str, records: list[VectorRecord]) -> None:
        """Insert or update records by id."""

    @abstractmethod
    def update(self, name: str, records: list[VectorRecord]) -> None:
        """Update existing records by id (records must already exist)."""

    @abstractmethod
    def get(
        self,
        name: str,
        ids: list[str],
        *,
        include_vectors: bool = False,
    ) -> list[VectorRecord]:
        """Return the stored records for the given ids (existing ones only)."""

    @abstractmethod
    def get_all(self, name: str) -> list[VectorRecord]:
        """Return every record in the collection, without vectors."""

    @abstractmethod
    def delete(
        self,
        name: str,
        *,
        ids: list[str] | None = None,
        where: MetadataFilter | None = None,
    ) -> None:
        """Delete records by id, by filter, or both."""

    @abstractmethod
    def search(
        self,
        name: str,
        query_vector: list[float],
        top_k: int,
        *,
        where: MetadataFilter | None = None,
    ) -> list[VectorSearchResult]:
        """Return the ``top_k`` most similar records, highest score first."""

    @abstractmethod
    def count(self, name: str) -> int:
        """Return the number of records in the collection."""
