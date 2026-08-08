"""Multi-turn chat orchestration.

:class:`ChatService` wires the pipeline into a conversation loop: guard the
input, load recent history, retrieve, pack a context prompt, call the LLM,
guard the output, extract citations, and persist both turns. Sessions are
created lazily, so callers can either pass a ``session_id`` to continue a
conversation or omit it to start a fresh one.

Every dependency is injectable and every blocking call is deferred, so tests
substitute fakes for the retriever, prompt builder, LLM, guardrails, and
database — no network, no models.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable

import structlog

from app.chat.citation import extract_citations
from app.chat.guardrails import Guardrails
from app.chat.memory import ChatMemory
from app.config.settings import Settings
from app.core.exceptions import GuardrailError, NotFoundError
from app.core.llm import LLMService
from app.core.prompts import PromptBuilder
from app.database.connection import Database
from app.models.chat import ChatMessage, ChatRole
from app.models.response import RAGResponse
from app.retrieval.retriever import Retriever
from app.vectorstore import MetadataFilter

__all__ = ["ChatService"]

_Monotonic = Callable[[], float]


class ChatService:
    """Runs the full RAG conversation loop with persisted history."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        retriever: Retriever | None = None,
        prompt_builder: PromptBuilder | None = None,
        llm: LLMService | None = None,
        guardrails: Guardrails | None = None,
        database: Database | None = None,
        memory: ChatMemory | None = None,
        clock: _Monotonic = time.monotonic,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._retriever = retriever or Retriever(settings, logger)
        self._prompt_builder = prompt_builder or PromptBuilder(settings, logger)
        self._llm = llm or LLMService(settings, logger)
        self._guardrails = guardrails or Guardrails(settings, logger)
        self._memory = memory or ChatMemory(
            database or Database(settings, logger),
            logger,
        )
        self._clock = clock or time.monotonic

    async def answer(
        self,
        query: str,
        *,
        session_id: str | None = None,
        top_k: int | None = None,
        collection: str | None = None,
        where: MetadataFilter | None = None,
        model: str | None = None,
    ) -> tuple[str, RAGResponse]:
        """Answer ``query``, persisting both turns, and return ``(session_id, response)``."""
        session_id, history = self._prepare(query, session_id)
        response = await self._generate(
            query,
            history,
            top_k=top_k,
            collection=collection,
            where=where,
            model=model,
        )
        self._memory.add_message(session_id, ChatRole.USER, query)
        self._memory.add_message(session_id, ChatRole.ASSISTANT, response.answer)
        self._logger.info(
            "chat_answer_completed",
            session_id=session_id,
            used_chunks=response.used_chunks,
            total_chunks=response.total_chunks,
            latency_ms=round(response.latency_ms, 2),
        )
        return session_id, response

    async def answer_stream(
        self,
        query: str,
        *,
        session_id: str | None = None,
        top_k: int | None = None,
        collection: str | None = None,
        where: MetadataFilter | None = None,
        model: str | None = None,
    ) -> AsyncIterator[dict]:
        """Stream an answer as events for an SSE endpoint.

        Yields ``{"type": "session", "session_id"}`` first, then
        ``{"type": "delta", "content"}`` per LLM chunk, and finally a
        ``{"type": "done", ...}`` event carrying the full answer, citations, and
        stats. Both turns are persisted only once generation succeeds.
        """
        started = self._clock()
        session_id, history = self._prepare(query, session_id)
        yield {"type": "session", "session_id": session_id}

        chunks = self._retriever.search(
            query,
            top_k=top_k,
            collection=collection,
            where=where,
        )
        prompt = self._prompt_builder.build(query, chunks)
        messages = self._messages(prompt, history)
        parts: list[str] = []
        async for delta in self._llm.chat_stream(messages, model=model):
            parts.append(delta)
            yield {"type": "delta", "content": delta}
        answer = "".join(parts)

        verdict = self._guardrails.check_output(answer)
        if not verdict.allowed:
            raise GuardrailError(detail="; ".join(verdict.reasons))
        citations = extract_citations(answer, list(prompt.packed_chunks))
        self._memory.add_message(session_id, ChatRole.USER, query)
        self._memory.add_message(session_id, ChatRole.ASSISTANT, answer)
        yield {
            "type": "done",
            "answer": answer,
            "citations": [citation.model_dump() for citation in citations],
            "used_chunks": prompt.used_chunks,
            "total_chunks": prompt.total_chunks,
            "latency_ms": (self._clock() - started) * 1000.0,
            "model": self._settings.llm_model,
        }

    def _prepare(self, query: str, session_id: str | None) -> tuple[str, list[ChatMessage]]:
        """Guard the input, resolve/create the session, and load history."""
        verdict = self._guardrails.check_input(query)
        if not verdict.allowed:
            raise GuardrailError(detail="; ".join(verdict.reasons))
        if session_id is None:
            session_id = self._memory.create_session().id
        elif self._memory.get_session(session_id) is None:
            raise NotFoundError(detail=f"Session {session_id!r} not found.")
        history = self._memory.get_history(
            session_id,
            limit=self._settings.chat_history_turns,
        )
        return session_id, history

    async def _generate(
        self,
        query: str,
        history: list[ChatMessage],
        *,
        top_k: int | None,
        collection: str | None,
        where: MetadataFilter | None,
        model: str | None,
    ) -> RAGResponse:
        """Run retrieval → prompt → LLM → guard → cite for a single turn."""
        started = self._clock()
        chunks = self._retriever.search(
            query,
            top_k=top_k,
            collection=collection,
            where=where,
        )
        prompt = self._prompt_builder.build(query, chunks)
        messages = self._messages(prompt, history)
        result = await self._llm.chat(messages, model=model)
        verdict = self._guardrails.check_output(result.text)
        if not verdict.allowed:
            raise GuardrailError(detail="; ".join(verdict.reasons))
        citations = extract_citations(result.text, list(prompt.packed_chunks))
        return RAGResponse(
            answer=result.text,
            citations=citations,
            used_chunks=prompt.used_chunks,
            total_chunks=prompt.total_chunks,
            latency_ms=(self._clock() - started) * 1000.0,
            model=result.model,
        )

    @staticmethod
    def _messages(prompt, history: list[ChatMessage]) -> list[ChatMessage]:
        """Compose the LLM call: fresh system prompt + history + current turn."""
        return [
            ChatMessage(role=ChatRole.SYSTEM, content=prompt.system),
            *history,
            ChatMessage(role=ChatRole.USER, content=prompt.user),
        ]
