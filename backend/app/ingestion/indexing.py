"""Document indexing orchestration.

:class:`IndexingService` wires the pipeline together: uploads are validated and
persisted to disk (:meth:`prepare_upload`), then backgrounded into
:meth:`index_receipt`, which runs the full ingest → chunk → embed → store chain
and returns the normalized :class:`Document`. Listing and deletion read the
vector store (the source of truth for what is actually searchable) and the
upload directory, never a duplicated metadata table.

Every dependency is injectable so tests swap in fakes for the embedder and the
vector store without ever touching a model or Chroma.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import structlog

from app.config.constants import SUPPORTED_INGESTION_EXTENSIONS
from app.config.settings import Settings
from app.core.embeddings import EmbeddingService
from app.core.exceptions import (
    FileSizeError,
    NotFoundError,
    UnsupportedFormatError,
)
from app.ingestion.chunker import Chunker
from app.ingestion.pipeline import IngestionPipeline
from app.models.chunk import Chunk
from app.models.document import Document, DocumentSummary
from app.vectorstore import ChromaVectorStore, MetadataFilter, VectorRecord, VectorStore

__all__ = ["IndexingService", "UploadReceipt"]


@dataclass(frozen=True)
class UploadReceipt:
    """A validated upload awaiting background indexing."""

    document_id: str
    filename: str
    upload_path: str
    file_size_bytes: int


class IndexingService:
    """Runs upload validation, background indexing, listing, and deletion."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        pipeline: IngestionPipeline | None = None,
        chunker: Chunker | None = None,
        embedder: EmbeddingService | None = None,
        store: VectorStore | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._pipeline = pipeline or IngestionPipeline(settings, logger)
        self._chunker = chunker or Chunker(settings, logger)
        self._embedder = embedder or EmbeddingService(settings, logger)
        self._store = store or ChromaVectorStore(settings, logger)

    # ------------------------------------------------------------------ #
    # Upload & indexing
    # ------------------------------------------------------------------ #
    def prepare_upload(self, filename: str, data: bytes) -> UploadReceipt:
        """Validate an upload, persist it, and return a receipt for indexing.

        Raises :class:`UnsupportedFormatError` for unknown extensions and
        :class:`FileSizeError` for documents over ``max_upload_bytes``.
        """
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_INGESTION_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_INGESTION_EXTENSIONS))
            raise UnsupportedFormatError(
                detail=f"Unsupported file type {suffix!r}. Supported types: {supported}."
            )
        if len(data) > self._settings.max_upload_bytes:
            raise FileSizeError(
                detail=(
                    f"File size {len(data)} bytes exceeds the maximum allowed "
                    f"{self._settings.max_upload_bytes} bytes."
                )
            )
        document_id = uuid4().hex
        upload_path = self._save_upload(document_id, suffix, data)
        self._logger.info(
            "upload_saved",
            document_id=document_id,
            filename=filename,
            size_bytes=len(data),
        )
        return UploadReceipt(
            document_id=document_id,
            filename=filename,
            upload_path=upload_path,
            file_size_bytes=len(data),
        )

    def index_receipt(self, receipt: UploadReceipt) -> Document:
        """Run the ingest → chunk → embed → store chain for a receipt.

        The on-disk file is named by ``document_id``; ingestion runs from the
        saved bytes with the *original* filename so ``source_name`` stays
        meaningful for citations and listings.
        """
        data = Path(receipt.upload_path).read_bytes()
        document = self._pipeline.ingest_bytes(
            receipt.filename,
            data,
            file_size_bytes=receipt.file_size_bytes,
        )
        self._index(document, document_id=receipt.document_id)
        self._logger.info(
            "document_indexed",
            document_id=receipt.document_id,
            title=document.title,
            pages=document.metadata.page_count,
        )
        return document

    # ------------------------------------------------------------------ #
    # Listing & deletion
    # ------------------------------------------------------------------ #
    def list_documents(self) -> list[DocumentSummary]:
        """Return a summary per indexed document, sorted by source name."""
        collection = self._settings.vector_collection
        try:
            records = self._store.get_all(collection)
        except NotFoundError:
            return []
        summaries: dict[str, dict[str, object]] = {}
        for record in records:
            document_id = record.metadata.get("document_id")
            if not document_id:
                continue
            entry = summaries.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "source_name": record.metadata.get("source_name") or "",
                    "chunk_count": 0,
                    "pages": set(),
                },
            )
            entry["chunk_count"] = int(entry["chunk_count"]) + 1
            page = record.metadata.get("page")
            if page is not None:
                entry["pages"].add(page)
        result = [
            DocumentSummary(
                document_id=entry["document_id"],
                source_name=entry["source_name"],
                chunk_count=entry["chunk_count"],
                page_count=len(entry["pages"]),
            )
            for entry in summaries.values()
        ]
        result.sort(key=lambda summary: summary.source_name)
        return result

    def delete_document(self, document_id: str) -> bool:
        """Remove a document's chunks and its upload file; return success."""
        collection = self._settings.vector_collection
        try:
            self._store.delete(collection, where=MetadataFilter({"document_id": document_id}))
        except NotFoundError:
            return False
        upload_removed = self._remove_upload(document_id)
        self._logger.info(
            "document_deleted",
            document_id=document_id,
            upload_removed=upload_removed,
        )
        return True

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _index(self, document: Document, *, document_id: str) -> None:
        """Chunk, embed, and store one document's chunks."""
        chunks = self._chunker.chunk(document)
        if not chunks:
            return
        vectors = self._embedder.embed_many([chunk.text for chunk in chunks])
        collection = self._settings.vector_collection
        self._store.ensure_collection(collection, len(vectors[0]))
        records = [
            VectorRecord(
                id=chunk.id,
                vector=vector,
                text=chunk.text,
                metadata=_chunk_metadata(
                    document_id=document_id,
                    source_name=document.source_name,
                    chunk=chunk,
                ),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._store.add(collection, records)

    def _save_upload(self, document_id: str, suffix: str, data: bytes) -> str:
        """Write an upload to disk under ``data/uploads/<id><suffix>``."""
        uploads_dir = Path(self._settings.uploads_dir)
        uploads_dir.mkdir(parents=True, exist_ok=True)
        path = uploads_dir / f"{document_id}{suffix}"
        path.write_bytes(data)
        return str(path)

    def _remove_upload(self, document_id: str) -> bool:
        """Best-effort remove the upload file(s) for a document."""
        uploads_dir = Path(self._settings.uploads_dir)
        removed = False
        for path in uploads_dir.glob(f"{document_id}.*"):
            path.unlink(missing_ok=True)
            removed = True
        return removed


def _chunk_metadata(*, document_id: str, source_name: str, chunk: Chunk) -> dict[str, object]:
    """Build vector-store metadata, omitting absent page/section fields."""
    metadata: dict[str, object] = {"document_id": document_id, "source_name": source_name}
    if chunk.page is not None:
        metadata["page"] = chunk.page
    if chunk.section is not None:
        metadata["section"] = chunk.section
    return metadata
