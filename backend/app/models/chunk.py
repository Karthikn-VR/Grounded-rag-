"""Chunk model.

A :class:`Chunk` is a contiguous, retrievable unit of a document produced by
the chunker. ``page`` and ``section`` make each chunk self-describing so
downstream phases can filter by source location (vector store metadata) and
attribute answers to precise citations.
"""

from __future__ import annotations

from uuid import uuid4

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A single retrievable unit of document text."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    document_id: str
    index: int = Field(ge=0)
    text: str
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    char_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
