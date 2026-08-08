"""Phase 11 — LLM service tests.

A fake ``httpx.AsyncClient`` records every request and returns canned responses,
so the suite runs with no network. Retries use an injected no-op sleep so
backoff never actually delays a test.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
import structlog

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, ValidationError
from app.core.llm import LLMService, _default_client_factory
from app.models.chat import ChatMessage, ChatRole

ENDPOINT = "https://api.example.com/v1"


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, lines: list[str] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self._lines = lines or []

    @property
    def is_error(self) -> bool:
        return self.status_code >= 400

    def json(self) -> dict:
        return self._payload

    async def aiter_lines(self) -> AsyncIterator[str]:
        for line in self._lines:
            yield line


class _FakeStream:
    def __init__(self, response: _FakeResponse) -> None:
        self._response = response

    async def __aenter__(self) -> _FakeResponse:
        return self._response

    async def __aexit__(self, *exc: object) -> bool:
        return False


class _FakeClient:
    """Deterministic httpx.AsyncClient stand-in."""

    def __init__(
        self,
        *,
        responses: list[_FakeResponse] | None = None,
        lines: list[str] | None = None,
        post_errors: list[Exception] | None = None,
        stream_errors: list[Exception] | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.lines = list(lines or [])
        self.post_errors = list(post_errors or [])
        self.stream_errors = list(stream_errors or [])
        self.post_calls: list[tuple[str, dict, dict, object]] = []
        self.stream_calls: list[tuple[str, str, dict, dict, object]] = []

    async def post(self, url: str, *, json: dict, headers: dict | None = None, timeout: object | None = None):
        self.post_calls.append((url, json, headers, timeout))
        if self.post_errors:
            raise self.post_errors.pop(0)
        return self.responses.pop(0) if self.responses else _FakeResponse(200, {})

    def stream(self, method: str, url: str, *, json: dict, headers: dict | None = None, timeout: object | None = None) -> _FakeStream:
        # Mirrors httpx.AsyncClient.stream: a regular method returning an async
        # context manager (not an awaitable), so `async with client.stream(...)`
        # works as the service expects.
        self.stream_calls.append((method, url, json, headers, timeout))
        if self.stream_errors:
            raise self.stream_errors.pop(0)
        return _FakeStream(_FakeResponse(200, None, lines=self.lines))


def _settings(**overrides: object) -> Settings:
    return Settings(llm_base_url=ENDPOINT, llm_api_key="test-secret-key", **overrides)


async def _no_sleep(_delay: float) -> None:
    return None


def _service(client: _FakeClient, **overrides: object) -> LLMService:
    return LLMService(
        _settings(**overrides),
        structlog.get_logger("test_llm"),
        client_factory=lambda: client,
        sleep=_no_sleep,
    )


def _messages() -> list[ChatMessage]:
    return [
        ChatMessage(role=ChatRole.SYSTEM, content="system prompt"),
        ChatMessage(role=ChatRole.USER, content="hello"),
    ]


# --------------------------------------------------------------------------- #
# Non-streaming chat
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_chat_request_shape_and_parse() -> None:
    client = _FakeClient(responses=[
        _FakeResponse(
            200,
            {
                "choices": [{"message": {"role": "assistant", "content": "hi there"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 2},
            },
        )
    ])
    result = await _service(client).chat(_messages(), temperature=0.7)
    assert result.text == "hi there"
    assert result.model == _settings().llm_model
    assert result.usage == {"prompt_tokens": 12, "completion_tokens": 2}

    url, payload, _headers, _timeout = client.post_calls[0]
    assert url == f"{ENDPOINT}/chat/completions"
    assert payload["model"] == _settings().llm_model
    assert payload["temperature"] == 0.7
    assert payload["stream"] is False
    assert payload["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "hello"},
    ]
    assert "test-secret-key" not in str(payload)  # the key never enters the body


@pytest.mark.asyncio
async def test_default_factory_attaches_bearer_header() -> None:
    client = _default_client_factory(_settings())()
    try:
        assert client.headers["Authorization"] == "Bearer test-secret-key"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_transport_error_is_retried_then_succeeds() -> None:
    client = _FakeClient(
        post_errors=[httpx.ConnectError("boom")],
        responses=[_FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})],
    )
    result = await _service(client).chat(_messages())
    assert result.text == "ok"
    assert len(client.post_calls) == 2  # initial attempt + one retry


@pytest.mark.asyncio
async def test_retries_exhausted_raises() -> None:
    client = _FakeClient(
        post_errors=[httpx.ConnectError("boom"), httpx.ConnectError("boom"), httpx.ConnectError("boom")],
    )
    with pytest.raises(ExternalServiceError):
        await _service(client).chat(_messages())


@pytest.mark.asyncio
async def test_http_retryable_status_is_retried() -> None:
    client = _FakeClient(
        responses=[
            _FakeResponse(503, {"error": "busy"}),
            _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}),
        ]
    )
    result = await _service(client).chat(_messages())
    assert result.text == "ok"
    assert len(client.post_calls) == 2


@pytest.mark.asyncio
async def test_non_retryable_http_error_raises_immediately() -> None:
    client = _FakeClient(responses=[_FakeResponse(400, {"error": "bad"})])
    with pytest.raises(ExternalServiceError):
        await _service(client).chat(_messages())
    assert len(client.post_calls) == 1  # 400 is not retried


@pytest.mark.asyncio
async def test_missing_assistant_message_raises() -> None:
    client = _FakeClient(responses=[_FakeResponse(200, {"choices": []})])
    with pytest.raises(ExternalServiceError):
        await _service(client).chat(_messages())


@pytest.mark.asyncio
async def test_non_json_response_raises() -> None:
    client = _FakeClient(responses=[_FakeResponse(200, "not json")])
    with pytest.raises(ExternalServiceError):
        await _service(client).chat(_messages())


@pytest.mark.asyncio
async def test_empty_messages_raises() -> None:
    with pytest.raises(ValidationError):
        await _service(_FakeClient()).chat([])


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_stream_yields_deltas() -> None:
    client = _FakeClient(lines=[
        'data: {"choices":[{"delta":{"content":"Hel"}}]}',
        'data: {"choices":[{"delta":{"content":"lo"}}]}',
        "data: [DONE]",
    ])
    chunks = [chunk async for chunk in _service(client).chat_stream(_messages())]
    assert chunks == ["Hel", "lo"]


@pytest.mark.asyncio
async def test_stream_ignores_non_content_events() -> None:
    client = _FakeClient(lines=[
        "data: [DONE]",
        'data: {"choices":[{"delta":{"role":"assistant"}}]}',
    ])
    chunks = [chunk async for chunk in _service(client).chat_stream(_messages())]
    assert chunks == []


@pytest.mark.asyncio
async def test_stream_transport_error_is_retried() -> None:
    client = _FakeClient(
        stream_errors=[httpx.ReadError("broken")],
        lines=['data: {"choices":[{"delta":{"content":"hi"}}]}', "data: [DONE]"],
    )
    chunks = [chunk async for chunk in _service(client).chat_stream(_messages())]
    assert chunks == ["hi"]
    assert len(client.stream_calls) == 2


@pytest.mark.asyncio
async def test_stream_request_payload_matches() -> None:
    client = _FakeClient(lines=["data: [DONE]"])
    chunks = [chunk async for chunk in _service(client).chat_stream(_messages())]
    assert chunks == []
    method, url, payload, _headers, _timeout = client.stream_calls[0]
    assert method == "POST"
    assert url == f"{ENDPOINT}/chat/completions"
    assert payload["stream"] is True
    assert "test-secret-key" not in str(payload)
