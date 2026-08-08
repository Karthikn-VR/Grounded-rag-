"""Plain-text document loader."""

from __future__ import annotations

from app.ingestion.loaders.base import DocumentLoader, LoaderResult, decode_text


class TxtLoader(DocumentLoader):
    """Loads a plain-text file as a single page with no headings."""

    def load_bytes(self, data: bytes) -> LoaderResult:
        return LoaderResult(raw_pages=[decode_text(data)])
