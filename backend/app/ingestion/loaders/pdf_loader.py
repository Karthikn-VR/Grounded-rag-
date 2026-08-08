"""PDF document loader built on pypdf.

Extracts text per page, flattens the outline (bookmarks) into headings, and
carries core document properties (title, author, creator, ...) for metadata.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

from pypdf import PasswordType, PdfReader

from app.core.exceptions import IngestionError
from app.ingestion.loaders.base import DocumentLoader, LoaderResult, RawHeading


class PdfLoader(DocumentLoader):
    """Loads a PDF file into per-page text plus outline headings."""

    def load_bytes(self, data: bytes) -> LoaderResult:
        try:
            reader = PdfReader(BytesIO(data))
        except Exception as exc:  # pypdf raises a range of low-level errors
            raise IngestionError(detail=f"Could not parse PDF: {exc}") from exc

        if reader.is_encrypted:
            self._require_unlocked(reader)

        raw_pages = [page.extract_text() or "" for page in reader.pages]
        headings = self._extract_outline(reader)
        source_metadata = self._source_metadata(reader, len(raw_pages))
        return LoaderResult(raw_pages=raw_pages, headings=headings, source_metadata=source_metadata)

    @staticmethod
    def _require_unlocked(reader: PdfReader) -> None:
        """Raise unless the PDF opens with an empty password (owner-unlocked)."""
        try:
            unlocked = reader.decrypt("") != PasswordType.NOT_DECRYPTED
        except Exception:  # any decrypt failure means the PDF is locked
            unlocked = False
        if not unlocked:
            raise IngestionError(detail="PDF is password-protected.")

    def _extract_outline(self, reader: PdfReader) -> list[RawHeading]:
        """Flatten ``reader.outline`` into ordered headings with page numbers."""

        def walk(items: Any, level: int) -> list[RawHeading]:
            found: list[RawHeading] = []
            for item in items or []:
                if isinstance(item, list):
                    found.extend(walk(item, level + 1))
                    continue
                title = getattr(item, "title", "")
                if not title or not str(title).strip():
                    continue
                page = self._outline_page(reader, item)
                found.append(
                    RawHeading(text=str(title).strip(), level=min(level, 6), page=page)
                )
            return found

        return walk(reader.outline, 1)

    @staticmethod
    def _outline_page(reader: PdfReader, destination: Any) -> int | None:
        try:
            return reader.get_destination_page_number(destination) + 1
        except Exception:  # outline destinations are best-effort
            return None

    @staticmethod
    def _source_metadata(reader: PdfReader, page_count: int) -> dict[str, Any]:
        meta: dict[str, Any] = {"page_count": page_count}
        info = reader.metadata
        if info is None:
            return meta
        for attr, key in (
            ("title", "title"),
            ("author", "author"),
            ("creator", "creator"),
            ("producer", "producer"),
            ("subject", "subject"),
            ("creation_date", "created_at"),
        ):
            value = getattr(info, attr, None)
            if value:
                meta[key] = value
        return meta
