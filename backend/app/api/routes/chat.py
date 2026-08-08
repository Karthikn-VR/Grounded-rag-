"""Chat API.

Two endpoints around :class:`ChatService`: a plain ``POST /chat`` returning the
full grounded answer as JSON, and ``POST /chat/stream`` returning the same
answer as a Server-Sent-Events stream (one ``data:`` frame per delta, ending
with a ``done`` frame carrying citations and stats).
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.dependencies import get_chat_service
from app.chat.service import ChatService
from app.models.response import RAGResponse
from app.vectorstore import MetadataFilter

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    """A single chat turn against the indexed documents."""

    query: str
    session_id: str | None = Field(default=None, description="Continue an existing session.")
    top_k: int | None = Field(default=None, ge=1)
    collection: str | None = Field(default=None, description="Override the default collection.")
    where: dict[str, Any] | None = Field(
        default=None,
        description="Metadata filter, e.g. {'document_id': 'abc'}.",
    )
    model: str | None = Field(default=None, description="Override the configured LLM model.")


class ChatResponse(BaseModel):
    """A completed chat turn with its persisted session."""

    session_id: str
    response: RAGResponse


@router.post("", response_model=ChatResponse, summary="Chat with your documents")
async def chat(
    request: ChatRequest,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Answer a query with citations, persisting the conversation."""
    session_id, response = await service.answer(
        request.query,
        session_id=request.session_id,
        top_k=request.top_k,
        collection=request.collection,
        where=MetadataFilter(request.where) if request.where else None,
        model=request.model,
    )
    return ChatResponse(session_id=session_id, response=response)


@router.post("/stream", summary="Chat with your documents (server-sent events)")
async def chat_stream(
    request: ChatRequest,
    service: ChatService = Depends(get_chat_service),
) -> StreamingResponse:
    """Stream answer deltas as SSE, ending with a ``done`` frame."""

    async def event_source():
        async for event in service.answer_stream(
            request.query,
            session_id=request.session_id,
            top_k=request.top_k,
            collection=request.collection,
            where=MetadataFilter(request.where) if request.where else None,
            model=request.model,
        ):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")
