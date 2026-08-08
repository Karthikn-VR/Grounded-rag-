"""Domain models for ingested documents.

A :class:`Document` is the normalized output of the ingestion pipeline: cleaned
text organized into pages, extracted headings, and descriptive metadata. It is
the unit consumed by later phases (chunking, embedding, indexing), so every
field is required to be meaningful rather than optional.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, computed_field


def _utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Heading(BaseModel):
    """A document heading (title, section, subsection).

    ``level`` follows the markdown convention (1 = top-level). ``page`` and
    ``offset`` are best-effort positions within the document and may be
    ``None`` when the loader could not resolve them.
    """

    text: str
    level: int = Field(ge=1, le=6)
    page: int | None = Field(default=None, ge=1)
    offset: int | None = Field(default=None, ge=0)


class DocumentPage(BaseModel):
    """A single page (or logical section) of a document.

    ``heading`` names the nearest preceding heading for that page, which lets
    downstream phases attribute content to its section.
    """

    number: int = Field(ge=1)
    text: str
    heading: str | None = None


class DocumentMetadata(BaseModel):
    """Descriptive metadata about an ingested document.

    ``extra`` carries format-specific properties (e.g. PDF creator/producer or
    DOCX paragraph count) that do not warrant dedicated fields.
    """

    source_name: str
    source_type: str
    title: str
    author: str | None = None
    created_at: datetime | None = None
    page_count: int = Field(default=0, ge=0)
    char_count: int = Field(default=0, ge=0)
    word_count: int = Field(default=0, ge=0)
    line_count: int = Field(default=0, ge=0)
    file_size_bytes: int = Field(default=0, ge=0)
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    """A compact, listable description of an indexed document."""

    document_id: str
    source_name: str
    chunk_count: int = Field(default=0, ge=0)
    page_count: int = Field(default=0, ge=0)


class Document(BaseModel):
    """The normalized result of the ingestion pipeline."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    source_name: str
    source_type: str
    full_text: str
    pages: list[DocumentPage] = Field(default_factory=list)
    headings: list[Heading] = Field(default_factory=list)
    content_hash: str
    metadata: DocumentMetadata
    ingested_at: datetime = Field(default_factory=_utc_now)

    @computed_field
    @property
    def title(self) -> str:
        """Convenience accessor mirroring :attr:`DocumentMetadata.title`."""
        return self.metadata.title
