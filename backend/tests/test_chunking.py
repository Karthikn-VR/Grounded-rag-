"""Phase 3 — chunking tests.

Fixtures are constructed as :class:`Document` models directly so page texts and
heading offsets are fully deterministic, plus one end-to-end pipeline -> chunker
integration test.
"""

from __future__ import annotations

from itertools import pairwise

import pytest
import structlog

from app.config.settings import Settings, get_settings
from app.core.exceptions import ValidationError
from app.ingestion.chunker import Chunker
from app.models.chunk import Chunk
from app.models.document import Document, DocumentMetadata, DocumentPage, Heading

_SENTENCE = "This is a fairly long paragraph with many sentences to split on. "
_PAGE_A = "First page sentence number one. First page sentence number two. First page sentence number three."
_PAGE_B = "Second page sentence number one. Second page sentence number two. Second page sentence number three."


def _document(pages: list[str], headings: list[Heading] | None = None, *, document_id: str = "doc-1") -> Document:
    """Build a Document with exact page texts and heading offsets."""
    full_text = "\n\n".join(pages)
    return Document(
        id=document_id,
        source_name="fixture.txt",
        source_type="txt",
        full_text=full_text,
        pages=[DocumentPage(number=index + 1, text=page) for index, page in enumerate(pages)],
        headings=headings or [],
        content_hash="a" * 64,
        metadata=DocumentMetadata(source_name="fixture.txt", source_type="txt", title="Fixture"),
    )


def _chunker(settings: Settings | None = None) -> Chunker:
    return Chunker(settings or get_settings(), structlog.get_logger("test_chunking"))


def _unique_sentences(count: int) -> str:
    """Build a long text of distinct sentences so overlap is detectable."""
    sentences = [
        f"This is unique sentence number {i} with plenty of words to split on."
        for i in range(count)
    ]
    return " ".join(sentences)


# --------------------------------------------------------------------------- #
# Size & recursion
# --------------------------------------------------------------------------- #
def test_every_chunk_within_size() -> None:
    document = _document([_SENTENCE * 30])
    chunks = _chunker().chunk(document, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 200 for chunk in chunks)


def test_splits_at_sentence_boundary() -> None:
    document = _document([_SENTENCE * 10])
    chunks = _chunker().chunk(document, chunk_size=200, chunk_overlap=0)
    # Sentences are ~55 chars; with size 200 every window should end on a " . " boundary.
    assert all(chunk.text.rstrip().endswith(".") for chunk in chunks[:-1])


def test_splits_long_word_by_characters() -> None:
    document = _document(["x" * 500])
    chunks = _chunker().chunk(document, chunk_size=100, chunk_overlap=0)
    assert len(chunks) == 5
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert chunks[0].text == "x" * 100


def test_single_short_document_is_one_chunk() -> None:
    document = _document(["short text"])
    chunks = _chunker().chunk(document)
    assert len(chunks) == 1
    assert chunks[0].text == "short text"
    assert chunks[0].index == 0


# --------------------------------------------------------------------------- #
# Overlap
# --------------------------------------------------------------------------- #
def test_overlap_between_consecutive_chunks() -> None:
    document = _document([_unique_sentences(40)])
    chunks = _chunker().chunk(document, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    for first, second in pairwise(chunks):
        # Each window after the first opens with the previous window's tail.
        assert second.text.startswith(first.text[-50:])


def test_zero_overlap_does_not_repeat() -> None:
    document = _document([_unique_sentences(40)])
    chunks = _chunker().chunk(document, chunk_size=200, chunk_overlap=0)
    assert len(chunks) > 1
    for first, second in pairwise(chunks):
        # With distinct sentences and no overlap, no window re-opens another's tail.
        assert not second.text.startswith(first.text[-50:])


# --------------------------------------------------------------------------- #
# Heading preservation
# --------------------------------------------------------------------------- #
HEADED_TEXT = (
    "Preamble content that belongs to no section.\n\n"
    "# Alpha\n\n"
    "Alpha body text goes here and describes the alpha part.\n\n"
    "## Beta\n\n"
    "Beta body text goes here and describes the beta part."
)


def test_section_paths() -> None:
    document = _document(
        [HEADED_TEXT],
        headings=[
            Heading(text="Alpha", level=1, offset=HEADED_TEXT.find("Alpha")),
            Heading(text="Beta", level=2, offset=HEADED_TEXT.find("Beta")),
        ],
    )
    chunks = _chunker().chunk(document)
    assert [chunk.section for chunk in chunks] == [None, "Alpha", "Alpha > Beta"]
    assert chunks[1].text.startswith("Alpha")
    assert chunks[2].text.startswith("Beta")


def test_no_chunk_crosses_heading_boundary() -> None:
    document = _document(
        [HEADED_TEXT],
        headings=[
            Heading(text="Alpha", level=1, offset=HEADED_TEXT.find("Alpha")),
            Heading(text="Beta", level=2, offset=HEADED_TEXT.find("Beta")),
        ],
    )
    chunks = _chunker().chunk(document, chunk_size=120, chunk_overlap=20)
    for chunk in chunks:
        if chunk.section == "Alpha":
            assert "Beta" not in chunk.text  # Alpha chunks never leak into Beta


def test_preamble_section_is_none() -> None:
    document = _document([HEADED_TEXT], headings=[Heading(text="Alpha", level=1, offset=HEADED_TEXT.find("Alpha"))])
    assert _chunker().chunk(document)[0].section is None


def test_single_section_without_headings() -> None:
    document = _document(["Some plain text without any headings."])
    chunks = _chunker().chunk(document)
    assert len(chunks) == 1
    assert chunks[0].section is None


# --------------------------------------------------------------------------- #
# Page preservation
# --------------------------------------------------------------------------- #
def test_pages_preserved_by_default() -> None:
    document = _document([_PAGE_A * 3, _PAGE_B * 3])
    chunks = _chunker().chunk(document, chunk_size=120, chunk_overlap=20)
    assert {chunk.page for chunk in chunks} == {1, 2}
    for chunk in chunks:
        assert chunk.text in document.pages[chunk.page - 1].text  # never spans pages


def test_pages_disabled_allows_crossing() -> None:
    document = _document([_PAGE_A * 3, _PAGE_B * 3])
    chunks = _chunker().chunk(
        document, chunk_size=120, chunk_overlap=20, preserve_pages=False
    )
    page_texts = [page.text for page in document.pages]
    assert any(not any(chunk.text in page for page in page_texts) for chunk in chunks)


# --------------------------------------------------------------------------- #
# Config & validation
# --------------------------------------------------------------------------- #
def test_defaults_from_settings() -> None:
    document = _document([_SENTENCE * 30])
    settings = Settings(chunk_size=200, chunk_overlap=40)
    chunks = _chunker(settings).chunk(document)
    assert all(len(chunk.text) <= 200 for chunk in chunks)


def test_explicit_args_override_settings() -> None:
    document = _document([_SENTENCE * 30])
    settings = Settings(chunk_size=9999, chunk_overlap=0)
    chunks = _chunker(settings).chunk(document, chunk_size=120, chunk_overlap=10)
    assert all(len(chunk.text) <= 120 for chunk in chunks)


def test_overlap_must_be_less_than_size() -> None:
    document = _document(["text"])
    with pytest.raises(ValidationError):
        _chunker().chunk(document, chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValidationError):
        _chunker().chunk(document, chunk_size=100, chunk_overlap=150)


def test_size_must_be_positive() -> None:
    document = _document(["text"])
    with pytest.raises(ValidationError):
        _chunker().chunk(document, chunk_size=0, chunk_overlap=0)


# --------------------------------------------------------------------------- #
# Edges & determinism
# --------------------------------------------------------------------------- #
def test_empty_document_returns_no_chunks() -> None:
    document = _document([""])
    assert _chunker().chunk(document) == []


def test_document_with_only_decorative_text() -> None:
    document = _document(["---\n\n***\n\n##"])
    assert _chunker().chunk(document) == []


def test_chunking_is_deterministic() -> None:
    document = _document(
        [HEADED_TEXT],
        headings=[
            Heading(text="Alpha", level=1, offset=HEADED_TEXT.find("Alpha")),
            Heading(text="Beta", level=2, offset=HEADED_TEXT.find("Beta")),
        ],
    )
    chunker = _chunker()
    first = chunker.chunk(document)
    second = chunker.chunk(document)
    assert [chunk.text for chunk in first] == [chunk.text for chunk in second]
    assert [chunk.section for chunk in first] == [chunk.section for chunk in second]


def test_chunk_model_fields() -> None:
    document = _document(["alpha"])
    (chunk,) = _chunker().chunk(document)
    assert isinstance(chunk, Chunk)
    assert chunk.document_id == "doc-1"
    assert chunk.char_count == len("alpha")
    assert chunk.word_count == 1


# --------------------------------------------------------------------------- #
# Integration
# --------------------------------------------------------------------------- #
def test_pipeline_to_chunker_integration() -> None:
    from app.ingestion.pipeline import (  # noqa: PLC0415 - lazy import for integration test
        IngestionPipeline,
    )

    pipeline = IngestionPipeline(get_settings(), structlog.get_logger("test_chunking"))
    markdown = (
        "# User Guide\n\n"
        "Welcome to the guide covering setup and usage.\n\n"
        "## Setup\n\n"
        "Install the package and configure environment variables.\n\n"
        "## Usage\n\n"
        "Run the pipeline to ingest documents and query them."
    )
    document = pipeline.ingest_bytes("guide.md", markdown.encode())
    chunks = _chunker().chunk(document)
    assert [chunk.section for chunk in chunks] == ["User Guide", "User Guide > Setup", "User Guide > Usage"]
    assert all(chunk.document_id == document.id for chunk in chunks)
    assert all(chunk.page == 1 for chunk in chunks)
