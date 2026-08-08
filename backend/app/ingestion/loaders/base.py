"""Shared loader contracts and helpers.

Every format loader implements :class:`DocumentLoader` and returns a
:class:`LoaderResult` — raw text split into pages, extracted headings, and any
format-native metadata. Loaders are stateless and know nothing about cleaning,
parsing, or metadata normalization; that is the job of downstream modules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def decode_text(data: bytes) -> str:
    """Decode raw bytes as UTF-8 (BOM-tolerant), falling back to cp1252.

    cp1252 is the most common legacy encoding for Windows-authored documents
    and a strict superset of latin-1, which keeps the fallback lossless for
    the vast majority of real-world text files.
    """
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252")


@dataclass(frozen=True)
class RawHeading:
    """A heading as extracted by a loader, before position normalization.

    ``offset``/``page`` are informational hints from the loader and may be
    ``None``; the parser recomputes reliable positions against the cleaned text.
    """

    text: str
    level: int
    offset: int | None = None
    page: int | None = None


@dataclass(frozen=True)
class LoaderResult:
    """Raw output of a loader, ready for cleaning and parsing."""

    raw_pages: list[str]
    headings: list[RawHeading] = field(default_factory=list)
    source_metadata: dict[str, Any] = field(default_factory=dict)


class DocumentLoader(ABC):
    """Reads one document format into raw text plus structure."""

    @abstractmethod
    def load_bytes(self, data: bytes) -> LoaderResult:
        """Load a document from raw bytes."""

    def load(self, path: Path | str) -> LoaderResult:
        """Load a document from a file on disk."""
        return self.load_bytes(Path(path).read_bytes())
