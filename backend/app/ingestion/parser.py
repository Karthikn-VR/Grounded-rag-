"""Document structure parsing.

Takes the cleaned page texts and raw headings from a loader and produces a
:class:`ParsedDocument`: the assembled full text, one :class:`DocumentPage` per
page, and headings resolved to reliable positions (page + character offset).

The page-offset helpers are module-level so downstream phases (e.g. the
chunker) can reuse the same boundary math without duplication.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.loaders.base import RawHeading
from app.models.document import DocumentPage, Heading

__all__ = ["ParsedDocument", "TextParser", "page_bounds", "page_for_offset"]

_PAGE_SEPARATOR = "\n\n"


def page_bounds(page_texts: list[str]) -> list[tuple[int, int]]:
    """Return ``(start, end)`` character offsets of each page in the full text.

    The full text is assumed to be ``page_texts`` joined with a blank line,
    matching how the parser assembles documents.
    """
    bounds: list[tuple[int, int]] = []
    cursor = 0
    for index, text in enumerate(page_texts):
        end = cursor + len(text)
        bounds.append((cursor, end))
        cursor = end + len(_PAGE_SEPARATOR) if index < len(page_texts) - 1 else end
    return bounds


def page_for_offset(bounds: list[tuple[int, int]], offset: int) -> int | None:
    """Return the 1-based page containing ``offset``, or ``None`` when unknown."""
    for page_number, (start, end) in enumerate(bounds, start=1):
        if start <= offset < end:
            return page_number
    return len(bounds) or None


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized document structure ready for metadata extraction."""

    full_text: str
    pages: list[DocumentPage]
    headings: list[Heading]


class TextParser:
    """Assembles pages and headings into a :class:`ParsedDocument`."""

    def parse(self, cleaned_pages: list[str], headings: list[RawHeading]) -> ParsedDocument:
        """Build a parsed document from cleaned page texts and raw headings."""
        full_text = _PAGE_SEPARATOR.join(cleaned_pages)
        bounds = page_bounds(cleaned_pages)
        resolved = self._resolve_headings(full_text, bounds, headings)
        pages = self._build_pages(cleaned_pages, resolved)
        return ParsedDocument(full_text=full_text, pages=pages, headings=resolved)

    def _resolve_headings(
        self,
        full_text: str,
        bounds: list[tuple[int, int]],
        headings: list[RawHeading],
    ) -> list[Heading]:
        """Relocate each heading and map it to a page, where possible.

        Heading text is searched in document order so offsets stay monotonic.
        When a heading cannot be found in the text (e.g. PDF outline titles
        that differ from body text), the loader-provided page is kept and the
        offset is left unset.
        """
        resolved: list[Heading] = []
        search_from = 0
        for raw in headings:
            offset = self._find_offset(full_text, raw.text, search_from)
            if offset is None:
                resolved.append(Heading(text=raw.text, level=raw.level, page=raw.page, offset=None))
                continue
            resolved.append(
                Heading(
                    text=raw.text,
                    level=raw.level,
                    page=page_for_offset(bounds, offset),
                    offset=offset,
                )
            )
            search_from = offset + len(raw.text)
        return resolved

    @staticmethod
    def _find_offset(full_text: str, heading: str, start: int) -> int | None:
        """Locate ``heading`` at or after ``start``; fall back to a global search."""
        index = full_text.find(heading, start)
        if index == -1:
            index = full_text.find(heading)
        return index if index != -1 else None

    @staticmethod
    def _build_pages(
        cleaned_pages: list[str],
        resolved: list[Heading],
    ) -> list[DocumentPage]:
        """Attach the nearest preceding heading to each page."""
        pages: list[DocumentPage] = []
        for number, text in enumerate(cleaned_pages, start=1):
            nearest = next(
                (
                    heading.text
                    for heading in reversed(resolved)
                    if heading.page is not None and heading.page <= number
                ),
                None,
            )
            pages.append(DocumentPage(number=number, text=text, heading=nearest))
        return pages
