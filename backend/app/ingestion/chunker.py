"""Document chunking.

Turns a :class:`Document` into a list of :class:`Chunk` units ready for
embedding and indexing. Chunking is section-aware and page-aware: a chunk never
crosses a heading boundary and, by default, never crosses a page boundary.
Within those boundaries text is split recursively, preferring paragraph ->
line -> sentence -> word -> character breaks, and adjacent pieces are merged
into windows of the target size with a configurable overlap.

Sizes are measured in characters, which is format-agnostic; token-aware
budgets belong to the prompt layer (a later phase).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import structlog

from app.config.settings import Settings
from app.core.exceptions import ValidationError
from app.ingestion.parser import page_bounds, page_for_offset
from app.models.chunk import Chunk
from app.models.document import Document, Heading

__all__ = ["Chunker"]

# Split priority: coarse structural boundaries first, down to single characters.
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "! ", "? ", " ", "")


@dataclass(frozen=True)
class _Section:
    """A contiguous span of the document under one heading path."""

    path: str | None
    start: int
    end: int


class Chunker:
    """Splits documents into page- and section-aware chunks."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
    ) -> None:
        self._settings = settings
        self._logger = logger

    def chunk(
        self,
        document: Document,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        preserve_pages: bool | None = None,
    ) -> list[Chunk]:
        """Chunk a document; per-call options override the configured defaults."""
        size = chunk_size if chunk_size is not None else self._settings.chunk_size
        overlap = chunk_overlap if chunk_overlap is not None else self._settings.chunk_overlap
        keep_pages = (
            preserve_pages if preserve_pages is not None else self._settings.chunk_preserve_pages
        )
        self._validate(size, overlap)

        if not document.full_text.strip():
            return []

        bounds = page_bounds([page.text for page in document.pages])
        sections = self._build_sections(document)
        blocks = self._page_blocks(sections, bounds) if keep_pages else [
            (section.start, section.end, section.path) for section in sections
        ]

        chunks: list[Chunk] = []
        for block_start, block_end, section in blocks:
            text = document.full_text[block_start:block_end]
            if not any(char.isalnum() for char in text):
                continue  # decoration (e.g. markdown "# " markers, rules) is not content
            pieces = _recursive_split(text, size, _SEPARATORS)
            for window, local_offset in _merge_splits(pieces, size, overlap):
                global_offset = block_start + local_offset
                chunks.append(
                    Chunk(
                        document_id=document.id,
                        index=len(chunks),
                        text=window,
                        page=page_for_offset(bounds, global_offset),
                        section=section,
                        char_count=len(window),
                        word_count=len(window.split()),
                    )
                )

        self._logger.info(
            "document_chunked",
            document_id=document.id,
            chunk_count=len(chunks),
            chunk_size=size,
            chunk_overlap=overlap,
            preserve_pages=keep_pages,
        )
        return chunks

    @staticmethod
    def _validate(chunk_size: int, chunk_overlap: int) -> None:
        """Reject impossible size/overlap combinations."""
        if chunk_size <= 0:
            raise ValidationError(detail=f"chunk_size must be positive, got {chunk_size}.")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValidationError(
                detail=f"chunk_overlap must satisfy 0 <= overlap < size, got overlap={chunk_overlap}, size={chunk_size}."
            )

    @staticmethod
    def _build_sections(document: Document) -> list[_Section]:
        """Partition the document into sections bounded by heading offsets.

        A section spans from its opening heading through the text before the
        next heading. The preamble before the first heading forms a section with
        no heading path.
        """
        located = sorted(
            (heading for heading in document.headings if heading.offset is not None),
            key=lambda heading: heading.offset,
        )
        if not located:
            return [_Section(path=None, start=0, end=len(document.full_text))]

        sections: list[_Section] = []
        stack: list[Heading] = []
        section_start = 0
        for heading in located:
            if heading.offset > section_start:
                sections.append(
                    _Section(path=_heading_path(stack), start=section_start, end=heading.offset)
                )
            while stack and stack[-1].level >= heading.level:
                stack.pop()
            stack.append(heading)
            section_start = heading.offset

        if section_start < len(document.full_text):
            sections.append(
                _Section(path=_heading_path(stack), start=section_start, end=len(document.full_text))
            )
        return sections

    @staticmethod
    def _page_blocks(
        sections: list[_Section],
        bounds: list[tuple[int, int]],
    ) -> list[tuple[int, int, str | None]]:
        """Subdivide sections at page boundaries when page bounds are known."""
        if not bounds:
            return [(section.start, section.end, section.path) for section in sections]

        blocks: list[tuple[int, int, str | None]] = []
        for section in sections:
            for start, end in bounds:
                start = max(section.start, start)
                end = min(section.end, end)
                if start < end:
                    blocks.append((start, end, section.path))
        return blocks


def _heading_path(stack: Sequence[Heading]) -> str | None:
    """Join the active heading stack into a breadcrumb path."""
    if not stack:
        return None
    return " > ".join(heading.text for heading in stack)


def _recursive_split(
    text: str,
    chunk_size: int,
    separators: Sequence[str],
) -> list[tuple[str, int]]:
    """Split ``text`` into pieces of at most ``chunk_size``, keeping offsets.

    Returns ``(piece, offset)`` pairs relative to ``text``. Splitting recurses
    over progressively finer separators; the final ``""`` separator is a hard
    character split. Separators are interleaved between pieces so concatenating
    the pieces reconstructs ``text`` exactly (used for lossless offset math).
    """
    if not text:
        return []
    if len(text) <= chunk_size:
        return [(text, 0)]

    separator = separators[0]
    if separator == "":
        return [(text[i : i + chunk_size], i) for i in range(0, len(text), chunk_size)]
    if separator not in text:
        return _recursive_split(text, chunk_size, separators[1:])

    parts = text.split(separator)
    result: list[tuple[str, int]] = []
    cursor = 0
    for index, part in enumerate(parts):
        if part:
            for piece, offset in _recursive_split(part, chunk_size, separators[1:]):
                result.append((piece, cursor + offset))
        if index < len(parts) - 1:
            result.append((separator, cursor + len(part)))
        cursor += len(part) + len(separator)
    return result


def _merge_splits(
    pieces: list[tuple[str, int]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, int]]:
    """Pack split pieces into windows of at most ``chunk_size``.

    Returns ``(text, start_offset)`` windows. Each window after the first
    starts with up to ``chunk_overlap`` characters from the tail of the previous
    window; overlap is trimmed so a window never exceeds ``chunk_size``.
    """
    windows: list[tuple[str, int]] = []
    buffer = ""
    buffer_start = 0

    for text, offset in pieces:
        if buffer and len(buffer) + len(text) <= chunk_size:
            buffer += text
            continue
        if buffer:
            windows.append((buffer, buffer_start))
            if len(text) < chunk_size:
                tail = min(chunk_overlap, chunk_size - len(text), len(buffer))
            else:
                tail = 0
            overlap = buffer[-tail:] if tail > 0 else ""
            buffer_start = buffer_start + len(buffer) - tail if tail > 0 else offset
            buffer = overlap + text
        else:
            buffer = text
            buffer_start = offset

    if buffer:
        windows.append((buffer, buffer_start))
    return windows
