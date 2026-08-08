"""Phase 2 — document ingestion tests.

Fixtures for every supported format are generated in-test (no binary files
committed): a minimal PDF built with computed xref offsets, a DOCX built with
python-docx, and plain text/markdown strings.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path

import pytest
import structlog

from app.config.settings import Settings, get_settings
from app.core.exceptions import (
    FileSizeError,
    IngestionError,
    NotFoundError,
    UnsupportedFormatError,
)
from app.ingestion.cleaner import TextCleaner
from app.ingestion.loaders import get_loader
from app.ingestion.loaders.base import RawHeading
from app.ingestion.loaders.docx_loader import DocxLoader
from app.ingestion.loaders.markdown_loader import MarkdownLoader
from app.ingestion.loaders.pdf_loader import PdfLoader
from app.ingestion.loaders.txt_loader import TxtLoader
from app.ingestion.metadata import MetadataExtractor
from app.ingestion.parser import TextParser
from app.ingestion.pipeline import IngestionPipeline

TXT_BYTES = b"Hello world.\n\nThis is a second paragraph with extra    spaces.\r\n"
MD_TEXT = "# Project Plan\n\nIntro paragraph.\n\n## Goals\n\n- Build a RAG system\n"


# --------------------------------------------------------------------------- #
# Fixture builders
# --------------------------------------------------------------------------- #
def _make_pdf(text: str = "Hello World") -> bytes:
    """Build a minimal one-page PDF whose content stream renders ``text``."""
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    body = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n".encode("ascii") + obj + b"\nendobj\n"
    xref_position = len(body)
    body += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    body += b"0000000000 65535 f \n"
    for offset in offsets:
        body += f"{offset:010d} 00000 n \n".encode("ascii")
    body += (
        b"trailer\n<< /Size "
        + str(len(objects) + 1).encode("ascii")
        + b" /Root 1 0 R >>\nstartxref\n"
    )
    body += str(xref_position).encode("ascii") + b"\n%%EOF\n"
    return bytes(body)


def _make_docx() -> bytes:
    from docx import Document  # noqa: PLC0415 - lazy import for fixture builder

    document = Document()
    props = document.core_properties
    props.title = "Quarterly Report"
    props.author = "Jane Doe"
    props.created = datetime(2026, 1, 1)  # docx props are naive by design
    document.add_heading("Quarterly Report", level=1)
    document.add_paragraph("Revenue grew by twenty percent.")
    document.add_heading("Outlook", level=2)
    document.add_paragraph("We remain optimistic.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _make_encrypted_pdf() -> bytes:
    from pypdf import PdfWriter  # noqa: PLC0415 - lazy import for fixture builder

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt(user_password="secret", owner_password="owner")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def pipeline() -> IngestionPipeline:
    return IngestionPipeline(get_settings(), structlog.get_logger("test_ingestion"))


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def test_txt_loader_single_page() -> None:
    result = TxtLoader().load_bytes(TXT_BYTES)
    assert len(result.raw_pages) == 1
    assert "Hello world." in result.raw_pages[0]
    assert result.headings == []


def test_txt_loader_encoding_fallback() -> None:
    result = TxtLoader().load_bytes(b"caf\xe9")  # invalid UTF-8 -> cp1252
    assert result.raw_pages[0] == "café"


def test_markdown_loader_headings() -> None:
    result = MarkdownLoader().load_bytes(MD_TEXT.encode())
    assert [(h.text, h.level) for h in result.headings] == [
        ("Project Plan", 1),
        ("Goals", 2),
    ]
    assert result.source_metadata["title"] == "Project Plan"


def test_markdown_loader_no_headings() -> None:
    result = MarkdownLoader().load_bytes(b"just body text")
    assert result.headings == []
    assert "title" not in result.source_metadata


def test_pdf_loader_pages_and_text() -> None:
    result = PdfLoader().load_bytes(_make_pdf())
    assert result.source_metadata["page_count"] == 1
    assert "Hello World" in result.raw_pages[0]


def test_pdf_loader_invalid_bytes() -> None:
    with pytest.raises(IngestionError):
        PdfLoader().load_bytes(b"this is not a pdf")


def test_pdf_loader_encrypted() -> None:
    with pytest.raises(IngestionError, match="password-protected"):
        PdfLoader().load_bytes(_make_encrypted_pdf())


def test_docx_loader_content() -> None:
    result = DocxLoader().load_bytes(_make_docx())
    assert result.source_metadata["title"] == "Quarterly Report"
    assert result.source_metadata["author"] == "Jane Doe"
    assert result.source_metadata["created_at"] == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert [(h.text, h.level) for h in result.headings] == [
        ("Quarterly Report", 1),
        ("Outlook", 2),
    ]
    assert "Revenue grew by twenty percent." in result.raw_pages[0]


def test_get_loader_routing() -> None:
    assert get_loader("pdf") is PdfLoader
    assert get_loader(".PDF") is PdfLoader
    assert get_loader("markdown") is MarkdownLoader
    assert get_loader(".md") is MarkdownLoader
    assert get_loader("txt") is TxtLoader
    assert get_loader("docx") is DocxLoader


def test_get_loader_unsupported() -> None:
    with pytest.raises(UnsupportedFormatError):
        get_loader("exe")


# --------------------------------------------------------------------------- #
# Cleaner
# --------------------------------------------------------------------------- #
def test_clean_collapses_inline_whitespace() -> None:
    assert TextCleaner().clean("  Hello   world \t here  ") == "Hello world here"


def test_clean_removes_control_chars() -> None:
    assert TextCleaner().clean("a\x00b\x01c") == "abc"
    assert TextCleaner().clean("keep\nnewline\ttab") == "keep\nnewline tab"


def test_clean_normalizes_unicode() -> None:
    assert TextCleaner().clean("ＡＢＣ①") == "ABC1"


def test_clean_normalizes_newlines() -> None:
    assert TextCleaner().clean("a\r\nb\rc") == "a\nb\nc"


def test_clean_collapses_blank_lines() -> None:
    assert TextCleaner().clean("a\n\n\n\nb") == "a\n\nb"


def test_clean_strips_line_and_outer_edges() -> None:
    assert TextCleaner().clean("a   \nb") == "a\nb"
    assert TextCleaner().clean("  hi  ") == "hi"


def test_clean_empty_input() -> None:
    assert TextCleaner().clean("") == ""


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def test_parse_single_page() -> None:
    parsed = TextParser().parse(["hello world"], [])
    assert parsed.full_text == "hello world"
    assert len(parsed.pages) == 1
    assert parsed.pages[0].number == 1
    assert parsed.pages[0].heading is None


def test_parse_multi_page() -> None:
    parsed = TextParser().parse(["page one", "page two"], [])
    assert parsed.full_text == "page one\n\npage two"
    assert [page.number for page in parsed.pages] == [1, 2]


def test_parse_heading_resolution() -> None:
    cleaned = ["Intro text here", "More content"]
    headings = [RawHeading(text="Intro text here", level=1)]
    parsed = TextParser().parse(cleaned, headings)
    resolved = parsed.headings[0]
    assert resolved.offset == 0
    assert resolved.page == 1


def test_parse_heading_not_found_keeps_loader_page() -> None:
    cleaned = ["alpha", "beta"]
    headings = [RawHeading(text="Phantom", level=2, page=3)]
    resolved = TextParser().parse(cleaned, headings).headings[0]
    assert resolved.text == "Phantom"
    assert resolved.level == 2
    assert resolved.page == 3
    assert resolved.offset is None


def test_parse_attributes_nearest_heading_to_pages() -> None:
    cleaned = ["Chapter One\n\ntext a", "text b"]
    headings = [RawHeading(text="Chapter One", level=1)]
    parsed = TextParser().parse(cleaned, headings)
    assert parsed.pages[0].heading == "Chapter One"
    assert parsed.pages[1].heading == "Chapter One"


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def test_metadata_title_precedence() -> None:
    extractor = MetadataExtractor()
    native = extractor.extract(
        source_name="report.txt",
        source_type="txt",
        loader_meta={"title": "  Native Title  "},
        cleaned_pages=["a"],
        full_text="a",
        file_size_bytes=1,
    )
    assert native.title == "Native Title"

    from_filename = extractor.extract(
        source_name="my_final-report.txt",
        source_type="txt",
        loader_meta={},
        cleaned_pages=["a"],
        full_text="a",
        file_size_bytes=1,
    )
    assert from_filename.title == "My Final Report"

    fallback = extractor.extract(
        source_name="",
        source_type="txt",
        loader_meta={},
        cleaned_pages=["a"],
        full_text="a",
        file_size_bytes=1,
    )
    assert fallback.title == "Untitled Document"


def test_metadata_counts() -> None:
    meta = MetadataExtractor().extract(
        source_name="report.txt",
        source_type="txt",
        loader_meta={},
        cleaned_pages=["a", "b"],
        full_text="one two\nthree",
        file_size_bytes=100,
    )
    assert meta.page_count == 2
    assert meta.char_count == len("one two\nthree")
    assert meta.word_count == 3
    assert meta.line_count == 2
    assert meta.file_size_bytes == 100
    assert meta.source_type == "txt"


def test_metadata_created_at_coercion() -> None:
    extractor = MetadataExtractor()
    naive = extractor.extract(
        source_name="a.txt", source_type="txt", loader_meta={"created_at": datetime(2026, 1, 1)},  # testing naive->UTC coercion
        cleaned_pages=["a"], full_text="a", file_size_bytes=1,
    )
    assert naive.created_at == datetime(2026, 1, 1, tzinfo=timezone.utc)

    pdf_string = extractor.extract(
        source_name="a.txt", source_type="txt", loader_meta={"created_at": "D:20240101123045"},
        cleaned_pages=["a"], full_text="a", file_size_bytes=1,
    )
    assert pdf_string.created_at == datetime(2024, 1, 1, 12, 30, 45, tzinfo=timezone.utc)


def test_metadata_extra_excludes_reserved() -> None:
    meta = MetadataExtractor().extract(
        source_name="a.pdf",
        source_type="pdf",
        loader_meta={"title": "T", "author": "A", "created_at": "D:20240101000000", "creator": "Test", "page_count": 3},
        cleaned_pages=["a"],
        full_text="a",
        file_size_bytes=1,
    )
    assert meta.extra == {"creator": "Test", "page_count": 3}


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def test_ingest_txt(pipeline: IngestionPipeline) -> None:
    doc = pipeline.ingest_bytes("notes.txt", TXT_BYTES)
    assert doc.source_type == "txt"
    assert doc.title == "Notes"
    assert len(doc.id) == 32
    assert len(doc.content_hash) == 64
    assert doc.metadata.word_count > 0
    assert "Hello world." in doc.full_text


def test_content_hash_stable_but_ids_unique(pipeline: IngestionPipeline) -> None:
    first = pipeline.ingest_bytes("a.txt", TXT_BYTES)
    second = pipeline.ingest_bytes("b.txt", TXT_BYTES)
    assert first.content_hash == second.content_hash
    assert first.id != second.id


def test_ingest_markdown(pipeline: IngestionPipeline) -> None:
    doc = pipeline.ingest_bytes("plan.md", MD_TEXT.encode())
    assert doc.title == "Project Plan"
    assert [(h.text, h.level, h.page) for h in doc.headings] == [
        ("Project Plan", 1, 1),
        ("Goals", 2, 1),
    ]
    assert doc.metadata.source_type == "md"


def test_ingest_pdf(pipeline: IngestionPipeline) -> None:
    doc = pipeline.ingest_bytes("doc.pdf", _make_pdf())
    assert doc.metadata.source_type == "pdf"
    assert doc.metadata.page_count == 1
    assert "Hello World" in doc.full_text


def test_ingest_docx(pipeline: IngestionPipeline) -> None:
    doc = pipeline.ingest_bytes("report.docx", _make_docx())
    assert doc.title == "Quarterly Report"
    assert doc.metadata.author == "Jane Doe"
    assert doc.metadata.created_at == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert doc.metadata.source_type == "docx"


def test_ingest_file(pipeline: IngestionPipeline, tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("File based ingestion.")
    doc = pipeline.ingest_file(path)
    assert doc.source_name == "notes.txt"
    assert doc.metadata.file_size_bytes == path.stat().st_size


def test_ingest_unsupported_extension(pipeline: IngestionPipeline) -> None:
    with pytest.raises(UnsupportedFormatError):
        pipeline.ingest_bytes("run.exe", b"data")


def test_ingest_missing_file(pipeline: IngestionPipeline) -> None:
    with pytest.raises(NotFoundError):
        pipeline.ingest_file(Path("definitely-missing.txt"))


def test_ingest_file_too_large() -> None:
    small = Settings(max_upload_bytes=10)
    pipe = IngestionPipeline(small, structlog.get_logger("test_ingestion"))
    with pytest.raises(FileSizeError):
        pipe.ingest_bytes("big.txt", b"x" * 11)


def test_ingest_empty_document(pipeline: IngestionPipeline) -> None:
    with pytest.raises(IngestionError, match="No text"):
        pipeline.ingest_bytes("empty.txt", b"")
