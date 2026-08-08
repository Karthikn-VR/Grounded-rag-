"""Ingestion pipeline.

Orchestrates the transformation of a source file into a normalized
:class:`Document`: loader -> cleaner -> parser -> metadata. The pipeline is
purely in-memory and side-effect free; persistence (upload API, vector store)
happens in later phases.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import structlog

from app.config.settings import Settings
from app.core.exceptions import FileSizeError, IngestionError, NotFoundError
from app.ingestion.cleaner import TextCleaner
from app.ingestion.loaders import get_loader
from app.ingestion.loaders.base import RawHeading
from app.ingestion.metadata import MetadataExtractor
from app.ingestion.parser import TextParser
from app.models.document import Document


class IngestionPipeline:
    """Turns files or raw bytes into normalized, content-hashed documents."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._cleaner = TextCleaner()
        self._parser = TextParser()
        self._metadata_extractor = MetadataExtractor()

    def ingest_file(self, path: str | Path) -> Document:
        """Ingest a document from a file on disk."""
        resolved = Path(path)
        if not resolved.exists():
            raise NotFoundError(detail=f"File not found: {resolved}")
        if not resolved.is_file():
            raise IngestionError(detail=f"Not a regular file: {resolved}")
        return self.ingest_bytes(
            filename=resolved.name,
            data=resolved.read_bytes(),
            file_size_bytes=resolved.stat().st_size,
        )

    def ingest_bytes(
        self,
        filename: str,
        data: bytes,
        *,
        file_size_bytes: int | None = None,
    ) -> Document:
        """Ingest a document from raw bytes (e.g. an uploaded file)."""
        source_type = Path(filename).suffix.lstrip(".").lower()
        self._check_size(data, file_size_bytes)

        result = get_loader(source_type)().load_bytes(data)
        cleaned_pages = [self._cleaner.clean(page) for page in result.raw_pages]
        cleaned_headings = [
            RawHeading(text=self._cleaner.clean(heading.text), level=heading.level, page=heading.page)
            for heading in result.headings
        ]

        parsed = self._parser.parse(cleaned_pages, cleaned_headings)
        if not parsed.full_text.strip():
            raise IngestionError(detail="No text could be extracted from the document.")

        content_hash = hashlib.sha256(parsed.full_text.encode("utf-8")).hexdigest()
        size = file_size_bytes if file_size_bytes is not None else len(data)
        metadata = self._metadata_extractor.extract(
            source_name=filename,
            source_type=source_type,
            loader_meta=result.source_metadata,
            cleaned_pages=cleaned_pages,
            full_text=parsed.full_text,
            file_size_bytes=size,
        )

        document = Document(
            source_name=filename,
            source_type=source_type,
            full_text=parsed.full_text,
            pages=parsed.pages,
            headings=parsed.headings,
            content_hash=content_hash,
            metadata=metadata,
        )

        self._logger.info(
            "document_ingested",
            document_id=document.id,
            title=metadata.title,
            source_type=source_type,
            pages=metadata.page_count,
            words=metadata.word_count,
            content_hash=content_hash,
        )
        return document

    def _check_size(self, data: bytes, file_size_bytes: int | None) -> None:
        """Reject documents larger than the configured upload limit."""
        size = file_size_bytes if file_size_bytes is not None else len(data)
        limit = self._settings.max_upload_bytes
        if size > limit:
            raise FileSizeError(
                detail=f"File size {size} bytes exceeds the maximum allowed {limit} bytes."
            )
