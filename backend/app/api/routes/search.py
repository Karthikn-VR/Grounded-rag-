"""Retrieval API.

Exposes the configured retrieval pipeline (semantic / BM25 / hybrid / rerank)
as a search endpoint. The query passes the input guardrail first, so
prompt-injection attempts never reach the index.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.dependencies import get_guardrails, get_logger, get_retriever
from app.chat.guardrails import Guardrails
from app.core.exceptions import GuardrailError
from app.retrieval.retriever import Retriever
from app.vectorstore import MetadataFilter

router = APIRouter(prefix="/search", tags=["search"])


class SearchRequest(BaseModel):
    """Parameters for a retrieval query."""

    query: str
    top_k: int | None = Field(default=None, ge=1, description="Results to return.")
    collection: str | None = Field(default=None, description="Override the default collection.")
    where: dict[str, Any] | None = Field(
        default=None,
        description="Metadata filter, e.g. {'document_id': 'abc'}.",
    )


class SearchResult(BaseModel):
    """One retrieved chunk."""

    id: str
    score: float
    text: str
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    """Ranked results for a query."""

    query: str
    results: list[SearchResult]


@router.post("", response_model=SearchResponse, summary="Retrieve chunks for a query")
def search(
    request: SearchRequest,
    retriever: Retriever = Depends(get_retriever),
    guardrails: Guardrails = Depends(get_guardrails),
    logger: structlog.typing.FilteringBoundLogger = Depends(get_logger),
) -> SearchResponse:
    """Guard the query, run the configured strategy, and return ranked chunks."""
    verdict = guardrails.check_input(request.query)
    if not verdict.allowed:
        raise GuardrailError(detail="; ".join(verdict.reasons))
    results = retriever.search(
        request.query,
        top_k=request.top_k,
        collection=request.collection,
        where=MetadataFilter(request.where) if request.where else None,
    )
    logger.info(
        "search_completed",
        query=request.query,
        results=len(results),
        mode=retriever.supported_modes,
    )
    return SearchResponse(
        query=request.query,
        results=[
            SearchResult(id=result.id, score=result.score, text=result.text, metadata=result.metadata)
            for result in results
        ],
    )
