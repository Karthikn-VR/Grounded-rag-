"""Token counting and truncation.

:class:`Tokenizer` wraps a tokenizer encoder (tiktoken by default) behind the
same lazy-load + injectable-factory pattern as :class:`EmbeddingService`:
importing this module never pulls in the encoder runtime, the encoder is
constructed on first use, and tests substitute a deterministic fake via
``encoder_factory``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import structlog

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, ValidationError

__all__ = ["TokenEncoder", "Tokenizer"]


class TokenEncoder(Protocol):
    """The encoder surface the tokenizer depends on (duck-typed)."""

    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


def _load_encoder() -> TokenEncoder:
    """Construct the default tiktoken encoder.

    The import is deferred so that importing this module never fails when
    tiktoken is absent; it is only needed when real token counting happens.
    """
    import tiktoken  # noqa: PLC0415 - deferred so tokenizers stay optional

    return tiktoken.get_encoding("cl100k_base")


class Tokenizer:
    """Counts tokens and truncates text to a token budget."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        encoder_factory: Callable[[], TokenEncoder] | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._encoder_factory = encoder_factory or _load_encoder
        self._encoder: TokenEncoder | None = None

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in ``text``."""
        return len(self._get_encoder().encode(text))

    def truncate(self, text: str, max_tokens: int) -> str:
        """Return ``text`` trimmed to at most ``max_tokens`` tokens."""
        if max_tokens < 0:
            raise ValidationError(
                detail=f"max_tokens must be non-negative, got {max_tokens}."
            )
        if not text:
            return ""
        encoder = self._get_encoder()
        tokens = encoder.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return encoder.decode(tokens[:max_tokens])

    def _get_encoder(self) -> TokenEncoder:
        """Return the cached encoder, loading it on first use."""
        if self._encoder is None:
            try:
                self._encoder = self._encoder_factory()
            except Exception as exc:
                raise ExternalServiceError(
                    detail=f"Could not load tokenizer encoder: {exc}"
                ) from exc
            self._logger.info("tokenizer_encoder_loaded")
        return self._encoder
