"""Markdown document loader.

Extracts heading structure (ATX headings ``#``..``######``) so downstream phases
can preserve section boundaries during chunking. The first level-1 heading is
recorded as the document title.
"""

from __future__ import annotations

import re

from app.ingestion.loaders.base import (
    DocumentLoader,
    LoaderResult,
    RawHeading,
    decode_text,
)

_ATX_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)


class MarkdownLoader(DocumentLoader):
    """Loads a markdown file as a single page with heading structure."""

    def load_bytes(self, data: bytes) -> LoaderResult:
        text = decode_text(data)
        headings: list[RawHeading] = [
            RawHeading(
                text=match.group(2),
                level=len(match.group(1)),
                offset=match.start(),
            )
            for match in _ATX_HEADING_RE.finditer(text)
        ]

        source_metadata: dict[str, str] = {}
        first_h1 = next((h for h in headings if h.level == 1), None)
        if first_h1 is not None:
            source_metadata["title"] = first_h1.text

        return LoaderResult(raw_pages=[text], headings=headings, source_metadata=source_metadata)
