"""Document metadata extraction.

Builds :class:`DocumentMetadata` from the source file and the extracted,
cleaned content. Title and author fall back gracefully when the format carries
no native properties.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.models.document import DocumentMetadata

_DEFAULT_TITLE = "Untitled Document"

# PDF dates look like "D:20240101123045" (trailing groups optional).
_PDF_DATE_RE = re.compile(r"^D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?")

_RESERVED_KEYS = frozenset({"title", "author", "created_at"})


class MetadataExtractor:
    """Extracts descriptive metadata from a source file and its content."""

    def extract(
        self,
        *,
        source_name: str,
        source_type: str,
        loader_meta: dict[str, Any],
        cleaned_pages: list[str],
        full_text: str,
        file_size_bytes: int,
    ) -> DocumentMetadata:
        """Build metadata for one ingested document."""
        return DocumentMetadata(
            source_name=source_name,
            source_type=source_type,
            title=self._title(source_name, loader_meta),
            author=self._author(loader_meta),
            created_at=self._created_at(loader_meta),
            page_count=len(cleaned_pages),
            char_count=len(full_text),
            word_count=len(full_text.split()),
            line_count=len(full_text.splitlines()),
            file_size_bytes=file_size_bytes,
            extra=self._extra(loader_meta),
        )

    @staticmethod
    def _title(source_name: str, loader_meta: dict[str, Any]) -> str:
        """Resolve the document title from native properties, else the filename."""
        native = loader_meta.get("title")
        if isinstance(native, str) and native.strip():
            return native.strip()
        stem = Path(source_name).stem.strip().replace("_", " ").replace("-", " ").strip()
        return stem.title() if stem else _DEFAULT_TITLE

    @staticmethod
    def _author(loader_meta: dict[str, Any]) -> str | None:
        author = loader_meta.get("author")
        if isinstance(author, str) and author.strip():
            return author.strip()
        return None

    @staticmethod
    def _created_at(loader_meta: dict[str, Any]) -> datetime | None:
        return MetadataExtractor._coerce_datetime(loader_meta.get("created_at"))

    @staticmethod
    def _extra(loader_meta: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in loader_meta.items() if key not in _RESERVED_KEYS and value is not None}

    @staticmethod
    def _coerce_datetime(value: Any) -> datetime | None:
        """Normalize a datetime, ISO string, or PDF date string to UTC."""
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        if not isinstance(value, str):
            return None
        value = value.strip()

        match = _PDF_DATE_RE.match(value)
        if match:
            groups = [int(part) for part in match.groups() if part is not None]
            parts = [groups[0]] + (groups[1:] or []) + [0] * (6 - len(groups))
            try:
                return datetime(*parts, tzinfo=timezone.utc)
            except ValueError:
                return None

        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
