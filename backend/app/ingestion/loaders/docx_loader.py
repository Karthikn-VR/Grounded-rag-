"""DOCX document loader built on python-docx.

Extracts paragraph text, infers heading levels from the paragraph style, flattens
tables into ``|``-delimited rows, and carries core document properties.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.exceptions import IngestionError
from app.ingestion.loaders.base import DocumentLoader, LoaderResult, RawHeading


class DocxLoader(DocumentLoader):
    """Loads a DOCX file into a single logical page with heading structure."""

    def load_bytes(self, data: bytes) -> LoaderResult:
        try:
            document = DocxDocument(BytesIO(data))
        except Exception as exc:  # zipfile/key errors for malformed .docx
            raise IngestionError(detail=f"Could not parse DOCX: {exc}") from exc

        lines: list[str] = []
        headings: list[RawHeading] = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            level = self._heading_level(paragraph)
            if level is not None:
                headings.append(RawHeading(text=text, level=level))
            lines.append(text)

        lines.extend(self._table_lines(document.tables))

        source_metadata = self._source_metadata(document, len(document.paragraphs), len(document.tables))
        return LoaderResult(raw_pages=["\n".join(lines)], headings=headings, source_metadata=source_metadata)

    @staticmethod
    def _heading_level(paragraph: Paragraph) -> int | None:
        """Map a paragraph's style to a heading level, or ``None`` for body text."""
        style = (paragraph.style.name or "").lower()
        if style.startswith("heading"):
            try:
                level = int(style.split()[-1])
            except ValueError:
                level = 1
            return max(1, min(level, 6))
        if style == "title":
            return 1
        return None

    @staticmethod
    def _table_lines(tables: list[Table]) -> list[str]:
        lines: list[str] = []
        for table in tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    lines.append(" | ".join(cells))
        return lines

    @staticmethod
    def _source_metadata(document: DocxDocument, paragraph_count: int, table_count: int) -> dict[str, Any]:
        meta: dict[str, Any] = {"paragraph_count": paragraph_count, "table_count": table_count}
        props = document.core_properties
        if props.title:
            meta["title"] = props.title
        if props.author:
            meta["author"] = props.author
        if props.created:
            meta["created_at"] = props.created
        return meta
