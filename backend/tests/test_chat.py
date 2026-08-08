"""Phase 14 — chat service, memory, and database tests.

Deterministic and offline: SQLite runs in-memory (or a tmp file for the
persistence-across-instances test), and every pipeline stage the chat service
touches — retrieval, prompt tokenizer, LLM, guardrails — is a fake or a
table-driven policy. No network, no models.
"""

from __future__ import annotations

import pytest
import structlog

from app.chat.guardrails import Guardrails
from app.chat.memory import ChatMemory
from app.chat.service import ChatService
from app.config.settings import Settings
from app.core.exceptions import GuardrailError, NotFoundError, ValidationError
from app.core.llm import LLMResponse
from app.core.prompts import PromptBuilder
from app.database.connection import Database
from app.models.chat import ChatMessage, ChatRole
from app.vectorstore import VectorSearchResult


def _logger() -> structlog.typing.FilteringBoundLogger:
    return structlog.get_logger("test_chat")


def _database(path: str = ":memory:") -> Database:
    database = Database(Settings(), _logger(), path=path)
    database.init_schema()
    return database


def _memory(database: Database) -> ChatMemory:
    return ChatMemory(database, _logger())


def _chunk(chunk_id: str, text: str, metadata: dict | None = None) -> VectorSearchResult:
    return VectorSearchResult(id=chunk_id, score=0.9, text=text, metadata=metadata or {})


class _FakeTokenizer:
    """count_tokens == character count; a large budget lets every chunk fit."""

    def count_tokens(self, text: str) -> int:
        return len(text)


class _FakeRetriever:
    def __init__(self, chunks: list[VectorSearchResult]) -> None:
        self.chunks = chunks

    def search(self, query: str, *, top_k=None, collection=None, where=None) -> list[VectorSearchResult]:
        return list(self.chunks)


class _FakeLLM:
    """Deterministic LLM: returns ``reply`` whole, streams it in 4-char chunks."""

    def __init__(self, reply: str = "Answer [1].", model: str = "fake-model") -> None:
        self.reply = reply
        self.model = model
        self.messages: list[ChatMessage] = []

    async def chat(self, messages: list[ChatMessage], *, model=None, temperature=None) -> LLMResponse:
        self.messages = list(messages)
        return LLMResponse(text=self.reply, model=model or self.model)

    async def chat_stream(self, messages: list[ChatMessage], *, model=None, temperature=None):
        self.messages = list(messages)
        for i in range(0, len(self.reply), 4):
            yield self.reply[i : i + 4]


class _Clock:
    """Returns a scripted sequence of monotonic timestamps."""

    def __init__(self, *times: float) -> None:
        self._times = list(times)
        self._i = 0

    def __call__(self) -> float:
        value = self._times[self._i]
        self._i += 1
        return value


def _service(
    *,
    settings: Settings | None = None,
    retriever: _FakeRetriever | None = None,
    llm: _FakeLLM | None = None,
    database: Database | None = None,
    clock: _Clock | None = None,
) -> ChatService:
    settings = settings or Settings()
    database = database or _database()
    return ChatService(
        settings,
        _logger(),
        retriever=retriever or _FakeRetriever([]),
        prompt_builder=PromptBuilder(settings, _logger(), tokenizer=_FakeTokenizer()),
        llm=llm or _FakeLLM(),
        guardrails=Guardrails(settings, _logger()),
        database=database,
        clock=clock,
    )


# --------------------------------------------------------------------------- #
# Database / memory
# --------------------------------------------------------------------------- #
def test_create_session_and_roundtrip() -> None:
    memory = _memory(_database())
    session = memory.create_session(title="Onboarding")
    assert session.title == "Onboarding"
    assert session.id
    assert memory.get_session(session.id) == session
    assert memory.get_session("missing") is None


def test_add_and_get_messages_in_order() -> None:
    memory = _memory(_database())
    session = memory.create_session()
    memory.add_message(session.id, ChatRole.USER, "Hello")
    memory.add_message(session.id, ChatRole.ASSISTANT, "Hi there")
    history = memory.get_history(session.id)
    assert [(message.role, message.content) for message in history] == [
        ("user", "Hello"),
        ("assistant", "Hi there"),
    ]


def test_history_limit_keeps_newest_in_order() -> None:
    memory = _memory(_database())
    session = memory.create_session()
    for i in range(5):
        memory.add_message(session.id, ChatRole.USER, f"q{i}")
    history = memory.get_history(session.id, limit=3)
    assert [message.content for message in history] == ["q2", "q3", "q4"]


def test_add_message_to_missing_session_raises() -> None:
    memory = _memory(_database())
    with pytest.raises(NotFoundError):
        memory.add_message("missing", ChatRole.USER, "hi")


def test_unknown_role_raises() -> None:
    memory = _memory(_database())
    session = memory.create_session()
    with pytest.raises(ValidationError):
        memory.add_message(session.id, "teller", "hi")


def test_delete_session_cascades_messages() -> None:
    database = _database()
    memory = _memory(database)
    session = memory.create_session()
    memory.add_message(session.id, ChatRole.USER, "hi")
    assert memory.delete_session(session.id) is True
    assert memory.get_session(session.id) is None
    assert memory.message_count(session.id) == 0
    assert memory.delete_session(session.id) is False


def test_list_sessions_most_recent_first() -> None:
    memory = _memory(_database())
    first = memory.create_session(title="first")
    second = memory.create_session(title="second")
    sessions = memory.list_sessions()
    assert [session.id for session in sessions] == [second.id, first.id]


def test_file_database_persists_across_instances(tmp_path) -> None:
    path = str(tmp_path / "rag.db")
    first = _memory(_database(path))
    session = first.create_session()
    first.add_message(session.id, ChatRole.USER, "stored")
    second = _memory(_database(path))
    assert second.get_history(session.id) == [
        ChatMessage(role=ChatRole.USER, content="stored"),
    ]


# --------------------------------------------------------------------------- #
# ChatService
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_answer_creates_session_cites_and_persists() -> None:
    database = _database()
    chunk = _chunk(
        "c0",
        "Alpha explains the setup.",
        {"document_id": "doc-1", "source_name": "guide.md", "page": 1},
    )
    llm = _FakeLLM(reply="See [1] for the setup.")
    service = _service(database=database, retriever=_FakeRetriever([chunk]), llm=llm)

    session_id, response = await service.answer("What is the setup?")

    assert session_id
    assert response.answer == "See [1] for the setup."
    assert len(response.citations) == 1
    assert response.citations[0].document_id == "doc-1"
    assert response.citations[0].source_name == "guide.md"
    assert response.citations[0].page == 1
    assert response.model == "fake-model"
    assert response.used_chunks == 1

    history = _memory(database).get_history(session_id)
    assert [(message.role, message.content) for message in history] == [
        (ChatRole.USER, "What is the setup?"),
        (ChatRole.ASSISTANT, "See [1] for the setup."),
    ]


@pytest.mark.asyncio
async def test_answer_reuses_session_and_sends_history() -> None:
    database = _database()
    memory = _memory(database)
    session = memory.create_session()
    memory.add_message(session.id, ChatRole.USER, "prior question")
    memory.add_message(session.id, ChatRole.ASSISTANT, "prior answer")
    llm = _FakeLLM(reply="Follow-up [1].")
    service = _service(
        database=database,
        retriever=_FakeRetriever([_chunk("c0", "Alpha text.", {"document_id": "d"})]),
        llm=llm,
    )

    session_id, response = await service.answer("follow up", session_id=session.id)

    assert session_id == session.id
    assert [message.role for message in llm.messages] == [
        ChatRole.SYSTEM,
        ChatRole.USER,
        ChatRole.ASSISTANT,
        ChatRole.USER,
    ]
    assert llm.messages[1].content == "prior question"
    assert llm.messages[2].content == "prior answer"
    assert response.answer == "Follow-up [1]."


@pytest.mark.asyncio
async def test_answer_input_guardrail_blocks_without_persisting() -> None:
    database = _database()
    service = _service(settings=Settings(max_input_chars=5), database=database)

    with pytest.raises(GuardrailError):
        await service.answer("a very long query that cannot fit")

    assert database.query_one("SELECT COUNT(*) AS n FROM sessions")["n"] == 0
    assert database.query_one("SELECT COUNT(*) AS n FROM messages")["n"] == 0


@pytest.mark.asyncio
async def test_answer_output_guardrail_blocks_without_persisting() -> None:
    database = _database()
    service = _service(
        settings=Settings(max_output_chars=5),
        database=database,
        llm=_FakeLLM(reply="This reply is far too long."),
    )

    with pytest.raises(GuardrailError):
        await service.answer("short")

    assert database.query_one("SELECT COUNT(*) AS n FROM messages")["n"] == 0


@pytest.mark.asyncio
async def test_answer_unknown_session_raises() -> None:
    service = _service()
    with pytest.raises(NotFoundError):
        await service.answer("hi", session_id="missing-session")


@pytest.mark.asyncio
async def test_latency_uses_injected_clock() -> None:
    service = _service(clock=_Clock(0.0, 1.25), llm=_FakeLLM(reply="ok"))
    _, response = await service.answer("hi")
    assert response.latency_ms == 1250.0


@pytest.mark.asyncio
async def test_answer_stream_emits_events_and_persists() -> None:
    database = _database()
    chunk = _chunk("c0", "Alpha explains the setup.", {"document_id": "doc-1"})
    llm = _FakeLLM(reply="The answer [1].")
    service = _service(database=database, retriever=_FakeRetriever([chunk]), llm=llm)

    events = [event async for event in service.answer_stream("question")]

    assert events[0]["type"] == "session"
    session_id = events[0]["session_id"]
    deltas = [event for event in events if event["type"] == "delta"]
    assert "".join(event["content"] for event in deltas) == "The answer [1]."
    done = events[-1]
    assert done["type"] == "done"
    assert done["answer"] == "The answer [1]."
    assert done["citations"][0]["document_id"] == "doc-1"
    assert done["used_chunks"] == 1
    assert len(_memory(database).get_history(session_id)) == 2


@pytest.mark.asyncio
async def test_answer_stream_reuses_provided_session() -> None:
    database = _database()
    session = _memory(database).create_session()
    service = _service(database=database, llm=_FakeLLM(reply="ok"))
    events = [event async for event in service.answer_stream("hi", session_id=session.id)]
    assert events[0]["session_id"] == session.id
