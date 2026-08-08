"""API response models.

:class:`RAGResponse` is the structured answer envelope returned by the chat
endpoint: the assistant text plus the :class:`Citation` list that grounds every
source it used. ``used_chunks`` / ``total_chunks`` expose how much context was
packed, and ``latency_ms`` / ``model`` capture the request's provenance.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A source the answer cites, mapped from the ``[n]`` markers in the text."""

    index: int = Field(ge=1, description="The [n] marker position in the answer.")
    document_id: str
    source_name: str | None = None
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    snippet: str


class RAGResponse(BaseModel):
    """A complete grounded answer."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    used_chunks: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    model: str = ""
