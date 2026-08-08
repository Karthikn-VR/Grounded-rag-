"""Document loader registry.

The extension-to-loader mapping is the single source of truth for which
document formats the system can ingest.
"""

from __future__ import annotations

from app.core.exceptions import UnsupportedFormatError
from app.ingestion.loaders.base import (
    DocumentLoader,
    LoaderResult,
    RawHeading,
    decode_text,
)
from app.ingestion.loaders.docx_loader import DocxLoader
from app.ingestion.loaders.markdown_loader import MarkdownLoader
from app.ingestion.loaders.pdf_loader import PdfLoader
from app.ingestion.loaders.txt_loader import TxtLoader

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "DocumentLoader",
    "DocxLoader",
    "LoaderResult",
    "MarkdownLoader",
    "PdfLoader",
    "RawHeading",
    "TxtLoader",
    "decode_text",
    "get_loader",
]

_EXTENSION_LOADERS: dict[str, type[DocumentLoader]] = {
    ".pdf": PdfLoader,
    ".md": MarkdownLoader,
    ".markdown": MarkdownLoader,
    ".txt": TxtLoader,
    ".docx": DocxLoader,
}

SUPPORTED_EXTENSIONS = frozenset(_EXTENSION_LOADERS)


def get_loader(extension: str) -> type[DocumentLoader]:
    """Return the loader class for an extension.

    Accepts ``"pdf"``, ``".pdf"``, or ``"PDF"``. Raises
    :class:`UnsupportedFormatError` for unknown formats.
    """
    normalized = extension.lower().strip().lstrip(".")
    try:
        return _EXTENSION_LOADERS[f".{normalized}"]
    except KeyError:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFormatError(
            detail=f"Unsupported document format '{extension}'. Supported formats: {supported}."
        ) from None
