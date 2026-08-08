"""Vector store package.

Exposes the storage contract (:class:`VectorStore`) and the Chroma-backed
implementation (:class:`ChromaVectorStore`) so the retrieval layer can depend
on the abstraction.
"""

from __future__ import annotations

from app.vectorstore.chroma import ChromaVectorStore
from app.vectorstore.interface import (
    MetadataFilter,
    VectorRecord,
    VectorSearchResult,
    VectorStore,
)
from app.vectorstore.utils import sanitize_metadata

__all__ = [
    "ChromaVectorStore",
    "MetadataFilter",
    "VectorRecord",
    "VectorSearchResult",
    "VectorStore",
    "sanitize_metadata",
]
