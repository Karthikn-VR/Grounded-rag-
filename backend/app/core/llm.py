"""LLM service.

:class:`LLMService` talks to the configured OpenAI-compatible endpoint
(``llm_base_url``) over httpx. The HTTP client is injectable via
``client_factory`` so tests substitute a deterministic fake and no network is
touched; the API key travels only in the ``Authorization`` header and is never
included in any error message.

Transient transport failures and 429/5xx responses are retried with exponential
backoff up to ``llm_max_retries``; every surfaced failure is a domain
:class:`ExternalServiceError`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import httpx
import structlog

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, ValidationError
from app.models.chat import ChatMessage

__all__ = ["LLMResponse", "LLMService"]

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
_SLEEP: Callable[[float], Any] = asyncio.sleep


@dataclass(frozen=True)
class LLMResponse:
    """A completed chat completion."""

    text: str
    model: str
    usage: dict[str, int] | None = None


def _default_client_factory(settings: Settings) -> Callable[[], httpx.AsyncClient]:
    """Build the production client factory bound to the configured endpoint."""

    def factory() -> httpx.AsyncClient:
        headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        return httpx.AsyncClient(
            timeout=settings.llm_request_timeout_seconds,
            headers=headers,
        )

    return factory


class LLMService:
    """Chat completions against an OpenAI-compatible endpoint."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
        sleep: Callable[[float], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._client_factory = client_factory or _default_client_factory(settings)
        self._sleep = sleep or _SLEEP
        self._client: httpx.AsyncClient | None = None

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Send a non-streaming completion and return the assistant's reply."""
        if not messages:
            raise ValidationError(detail="At least one message is required.")
        payload = self._payload(messages, model=model, temperature=temperature, stream=False)
        response = await self._request_with_retry(payload)
        return self._parse(response, payload)

    async def chat_stream(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        """Stream the assistant's reply as text chunks (SSE)."""
        if not messages:
            raise ValidationError(detail="At least one message is required.")
        payload = self._payload(messages, model=model, temperature=temperature, stream=True)
        async for chunk in self._stream_with_retry(payload):
            yield chunk

    def _payload(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None,
        temperature: float | None,
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": model or self._settings.llm_model,
            "messages": [message.to_wire() for message in messages],
            "temperature": temperature if temperature is not None else self._settings.llm_temperature,
            "stream": stream,
        }

    def _endpoint(self) -> str:
        return f"{self._settings.llm_base_url.rstrip('/')}/chat/completions"

    def _get_client(self) -> httpx.AsyncClient:
        """Return the cached client, building it on first use."""
        if self._client is None:
            self._client = self._client_factory()
        return self._client

    async def _request_with_retry(self, payload: dict[str, Any]) -> httpx.Response:
        """POST the payload, retrying transient failures with backoff."""
        last_error: Exception | None = None
        for attempt in range(self._settings.llm_max_retries + 1):
            try:
                response = await self._get_client().post(
                    self._endpoint(),
                    json=payload,
                )
            except httpx.TransportError as exc:
                last_error = exc
                self._logger.warning("llm_transport_error", attempt=attempt, error=str(exc))
                await self._backoff(attempt, "transport")
                continue
            if response.status_code in _RETRYABLE_STATUSES:
                last_error = ExternalServiceError(
                    detail=f"LLM endpoint returned HTTP {response.status_code}."
                )
                self._logger.warning("llm_http_retry", attempt=attempt, status=response.status_code)
                await self._backoff(attempt, f"http_{response.status_code}")
                continue
            if response.is_error:
                raise ExternalServiceError(
                    detail=f"LLM endpoint returned HTTP {response.status_code}."
                )
            return response
        raise ExternalServiceError(detail=f"LLM request failed after retries: {last_error}")

    async def _stream_with_retry(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        """Open an SSE stream, retrying transient failures with backoff."""
        for attempt in range(self._settings.llm_max_retries + 1):
            try:
                async with self._get_client().stream("POST", self._endpoint(), json=payload) as response:
                    if response.is_error:
                        raise ExternalServiceError(
                            detail=f"LLM endpoint returned HTTP {response.status_code}."
                        )
                    async for chunk in self._iter_deltas(response):
                        yield chunk
                return
            except httpx.TransportError as exc:  # noqa: PERF203 - retries require try/except inside the loop
                self._logger.warning("llm_stream_transport_error", attempt=attempt, error=str(exc))
                await self._backoff(attempt, "transport")
            except ExternalServiceError:
                raise
        raise ExternalServiceError(detail="LLM stream failed after retries.")

    async def _iter_deltas(self, response: httpx.Response) -> AsyncIterator[str]:
        """Yield content deltas from an SSE chat completion response."""
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[len("data: ") :].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except ValueError:
                continue
            choices = event.get("choices")
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield content

    def _parse(self, response: httpx.Response, payload: dict[str, Any]) -> LLMResponse:
        """Extract the assistant text and usage from a chat completion body."""
        try:
            body = response.json()
        except ValueError as exc:
            raise ExternalServiceError(detail="LLM returned a non-JSON response.") from exc
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ExternalServiceError(
                detail="LLM response was missing an assistant message."
            ) from exc
        usage = body.get("usage")
        return LLMResponse(text=text or "", model=payload["model"], usage=usage)

    async def _backoff(self, attempt: int, reason: str) -> None:
        """Sleep with exponential backoff before the next retry."""
        if attempt >= self._settings.llm_max_retries:
            return
        delay = min(2.0**attempt, 8.0) * 0.5
        await self._sleep(delay)
        self._logger.debug("llm_retry_scheduled", attempt=attempt, delay=delay, reason=reason)
