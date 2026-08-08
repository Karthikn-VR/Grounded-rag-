"""Context-aware prompt assembly.

:class:`PromptBuilder` turns a query and its retrieved chunks into the system
and user messages sent to the LLM. Chunks are packed into the context window up
to a token budget (``settings.max_context_tokens``), lowest-ranked chunks cut
first, and every chunk contributes its source metadata — document, page, and
section — so downstream phases can attribute answers to precise citations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import structlog

from app.config.settings import Settings
from app.core.exceptions import ValidationError
from app.core.tokenizer import Tokenizer
from app.vectorstore import VectorSearchResult

__all__ = ["Prompt", "PromptBuilder", "format_chunk_block", "format_source"]

SYSTEM_INSTRUCTIONS = (
    "You are a precise retrieval-augmented assistant. Answer the user's question "
    "using only the provided context. If the context does not contain the answer, "
    "say so rather than guessing. Cite sources as [n]."
)
USER_HEADER = "Answer the question using the numbered context below. Cite sources as [n]."
CONTEXT_LABEL = "Context:\n"
QUESTION_LABEL = "\nQuestion: "
_BLOCK_SEPARATOR = "\n"


@dataclass(frozen=True)
class Prompt:
    """A system/user message pair ready for the LLM, plus packing stats.

    ``packed_chunks`` is the exact subset of chunks that made it into the
    context window, in ``[n]`` order — citation extraction maps markers against
    this list, never against the full candidate set.
    """

    system: str
    user: str
    used_chunks: int
    total_chunks: int
    packed_chunks: tuple[VectorSearchResult, ...] = ()


def format_source(metadata: dict[str, Any]) -> str:
    """Render chunk metadata as a compact source label, or ``""`` when empty.

    Prefers ``source_name``, falling back to ``document_id``, then appends the
    page and section. The label feeds both the prompt's ``[n] (source)`` markers
    and, later, citation extraction.
    """
    parts: list[str] = []
    name = metadata.get("source_name") or metadata.get("document_id")
    if name:
        parts.append(str(name))
    page = metadata.get("page")
    if page is not None:
        parts.append(f"p.{page}")
    section = metadata.get("section")
    if section:
        parts.append(f"§{section}")
    return ", ".join(parts)


def format_chunk_block(index: int, chunk: VectorSearchResult) -> str:
    """Render one numbered context block: ``"[n] (source)\\ntext"``."""
    source = format_source(chunk.metadata)
    label = f"[{index}]" + (f" ({source})" if source else "")
    return f"{label}\n{chunk.text}"


class PromptBuilder:
    """Packs ranked chunks into a budget-aware system/user prompt."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._tokenizer = tokenizer or Tokenizer(settings, logger)

    def build(
        self,
        query: str,
        chunks: list[VectorSearchResult],
        *,
        max_context_tokens: int | None = None,
    ) -> Prompt:
        """Pack ``chunks`` (best first) into the context budget and return the prompt.

        Chunks are added in the given order while tokens remain. A chunk that
        would exceed the remaining budget is skipped rather than ending the
        pack, so a huge mid-list chunk never blocks the smaller ones behind it;
        the lower-ranked chunks are still the ones dropped first.
        """
        if not query or not query.strip():
            raise ValidationError(detail="Query must be non-empty text.")
        budget = (
            max_context_tokens
            if max_context_tokens is not None
            else self._settings.max_context_tokens
        )
        if budget < 1:
            raise ValidationError(
                detail=f"max_context_tokens must be at least 1, got {budget}."
            )

        tokenizer = self._tokenizer
        fixed = tokenizer.count_tokens(USER_HEADER + QUESTION_LABEL + query)
        if fixed > budget:
            raise ValidationError(
                detail=f"Query and prompt scaffolding exceed the context budget of {budget} tokens."
            )
        remaining = budget - fixed

        blocks: list[str] = []
        packed: list[VectorSearchResult] = []
        used = 0
        for chunk in chunks:
            block = format_chunk_block(len(packed) + 1, chunk)
            cost = tokenizer.count_tokens(block)
            if used + cost > remaining:
                continue  # this chunk cannot fit; try the next one
            packed.append(chunk)
            blocks.append(block)
            used += cost

        context = CONTEXT_LABEL + _BLOCK_SEPARATOR.join(blocks) if blocks else ""
        user = f"{USER_HEADER}\n\n{context}{QUESTION_LABEL}{query}"
        self._logger.info(
            "prompt_built",
            chunks=len(chunks),
            used_chunks=len(blocks),
            context_tokens=used,
        )
        return Prompt(
            system=SYSTEM_INSTRUCTIONS,
            user=user,
            used_chunks=len(blocks),
            total_chunks=len(chunks),
            packed_chunks=tuple(packed),
        )
