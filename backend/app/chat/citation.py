"""Citation extraction.

The prompt instructs the LLM to cite sources as ``[n]`` markers matching the
packed context blocks. :func:`extract_citations` scans an answer for those
markers and maps each one back to the chunk it references, building a
:class:`Citation` for every valid, unique marker. Out-of-range markers are
ignored so a hallucinated index never surfaces as a citation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.models.response import Citation
from app.vectorstore import VectorSearchResult

__all__ = ["extract_citations"]

_MARKER = re.compile(r"\[(\d{1,3})\]")
_SNIPPET_MAX_CHARS = 240


def extract_citations(answer: str, chunks: Sequence[VectorSearchResult]) -> list[Citation]:
    """Map ``[n]`` markers in ``answer`` to the chunks they reference.

    ``chunks`` must be the packed context blocks in prompt order, so marker
    ``n`` corresponds to ``chunks[n - 1]``. Markers are deduplicated and any
    marker outside ``[1, len(chunks)]`` is skipped.
    """
    citations: list[Citation] = []
    seen: set[int] = set()
    for match in _MARKER.finditer(answer):
        index = int(match.group(1))
        if index < 1 or index > len(chunks):
            continue
        if index in seen:
            continue
        seen.add(index)
        chunk = chunks[index - 1]
        citations.append(
            Citation(
                index=index,
                document_id=chunk.metadata.get("document_id", ""),
                source_name=chunk.metadata.get("source_name"),
                page=chunk.metadata.get("page"),
                section=chunk.metadata.get("section"),
                snippet=_snippet(chunk.text),
            )
        )
    return citations


def _snippet(text: str) -> str:
    """Return a short excerpt of ``text`` with an ellipsis when truncated."""
    if len(text) <= _SNIPPET_MAX_CHARS:
        return text
    return text[:_SNIPPET_MAX_CHARS].rstrip() + "…"
