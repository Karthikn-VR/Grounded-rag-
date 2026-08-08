"""Core infrastructure package.

Re-exports the embedding service so consumers can rely on the package name
(``app.core``) rather than the module path.
"""

from __future__ import annotations

from app.core.embeddings import EmbeddingModel, EmbeddingService

__all__ = ["EmbeddingModel", "EmbeddingService"]
