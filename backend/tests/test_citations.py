"""Phase 13 — citation extraction + response model tests.

Deterministic: markers in a fake answer are mapped against fake chunks carrying
the metadata the ingestion pipeline writes (document_id, source_name, page,
section). No model, no network.
"""

from __future__ import annotations

from app.chat.citation import extract_citations
from app.models.response import Citation, RAGResponse
from app.vectorstore import VectorSearchResult


def _chunk(chunk_id: str, text: str, metadata: dict | None = None) -> VectorSearchResult:
    return VectorSearchResult(id=chunk_id, score=0.5, text=text, metadata=metadata or {})


def _chunks() -> list[VectorSearchResult]:
    return [
        _chunk(
            "c0",
            "Alpha explains the setup.",
            {"document_id": "doc-1", "source_name": "guide.md", "page": 1, "section": "Intro"},
        ),
        _chunk(
            "c1",
            "Beta covers configuration.",
            {"document_id": "doc-1", "source_name": "guide.md", "page": 2, "section": "Config"},
        ),
        _chunk(
            "c2",
            "Gamma is a later detail.",
            {"document_id": "doc-2", "page": 4},
        ),
    ]


def test_markers_map_to_chunk_metadata() -> None:
    citations = extract_citations("See [1] and [2] for details.", _chunks())
    assert [c.index for c in citations] == [1, 2]
    first = citations[0]
    assert first.document_id == "doc-1"
    assert first.source_name == "guide.md"
    assert first.page == 1
    assert first.section == "Intro"
    assert first.snippet == "Alpha explains the setup."
    second = citations[1]
    assert second.page == 2
    assert second.section == "Config"


def test_markers_without_full_metadata() -> None:
    citations = extract_citations("Refer to [3].", _chunks())
    assert len(citations) == 1
    assert citations[0].document_id == "doc-2"
    assert citations[0].source_name is None
    assert citations[0].page == 4
    assert citations[0].section is None


def test_duplicate_markers_are_deduplicated() -> None:
    citations = extract_citations("Point [1] and again [1].", _chunks())
    assert [c.index for c in citations] == [1]


def test_out_of_range_markers_are_ignored() -> None:
    citations = extract_citations("Citations [0] [4] [99] are bogus.", _chunks())
    assert citations == []


def test_markers_ignored_across_multiline() -> None:
    citations = extract_citations("First line [2].\nSecond line [1].", _chunks())
    assert [c.index for c in citations] == [2, 1]


def test_no_markers_produce_no_citations() -> None:
    assert extract_citations("No citations here.", _chunks()) == []


def test_snippet_is_truncated_with_ellipsis() -> None:
    long_text = "word " * 100
    citations = extract_citations("See [1].", [_chunk("c0", long_text, {"document_id": "d"})])
    assert citations[0].snippet.endswith("…")
    assert len(citations[0].snippet) <= 241  # 240 chars (rstripped) + ellipsis


def test_empty_chunks_ignore_all_markers() -> None:
    assert extract_citations("See [1].", []) == []


def test_rag_response_serializes_cleanly() -> None:
    response = RAGResponse(
        answer="Answer [1].",
        citations=[Citation(index=1, document_id="doc-1", snippet="snippet")],
        used_chunks=2,
        total_chunks=5,
        latency_ms=123.4,
        model="qwen3-coder",
    )
    data = response.model_dump()
    assert data["answer"] == "Answer [1]."
    assert data["citations"][0]["document_id"] == "doc-1"
    assert data["latency_ms"] == 123.4
    assert data["model"] == "qwen3-coder"
    assert data["used_chunks"] == 2
    assert data["total_chunks"] == 5


def test_rag_response_defaults() -> None:
    response = RAGResponse(answer="Hello")
    assert response.citations == []
    assert response.used_chunks == 0
    assert response.total_chunks == 0
    assert response.latency_ms == 0.0
    assert response.model == ""
