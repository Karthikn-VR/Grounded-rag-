"""Document upload, listing, and deletion API.

Upload validates the payload (extension + size) synchronously, persists the
source file, and hands indexing to a background task so the request returns
immediately. Listing and deletion read the vector store, which is the source of
truth for what is actually searchable.
"""

from __future__ import annotations

from typing import Annotated

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile
from pydantic import BaseModel, Field

from app.api.dependencies import get_indexing_service, get_logger, get_settings
from app.config.settings import Settings
from app.core.exceptions import FileSizeError, NotFoundError, ValidationError
from app.ingestion.indexing import IndexingService
from app.models.document import DocumentSummary

router = APIRouter(prefix="/documents", tags=["documents"])

# Uploads are read in bounded chunks so an oversized file fails before it is
# ever fully buffered in memory.
_UPLOAD_CHUNK_BYTES = 1024 * 1024


class UploadResponse(BaseModel):
    """The result of accepting an upload for background indexing."""

    document_id: str
    filename: str
    size_bytes: int = Field(ge=0)
    status: str = "indexing"


@router.post(
    "",
    response_model=UploadResponse,
    status_code=202,
    summary="Upload a document for background indexing",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(description="Source document to index.")],
    indexer: IndexingService = Depends(get_indexing_service),
    settings: Settings = Depends(get_settings),
    logger: structlog.typing.FilteringBoundLogger = Depends(get_logger),
) -> UploadResponse:
    """Validate and persist an upload, then index it in the background."""
    if not file.filename:
        raise ValidationError(detail="Upload is missing a filename.")
    data = await _read_upload(file, settings.max_upload_bytes)
    receipt = indexer.prepare_upload(file.filename, data)
    background_tasks.add_task(indexer.index_receipt, receipt)
    logger.info(
        "upload_accepted",
        document_id=receipt.document_id,
        filename=receipt.filename,
        size_bytes=receipt.file_size_bytes,
    )
    return UploadResponse(
        document_id=receipt.document_id,
        filename=receipt.filename,
        size_bytes=receipt.file_size_bytes,
    )


@router.get(
    "",
    response_model=list[DocumentSummary],
    summary="List indexed documents",
)
def list_documents(
    indexer: IndexingService = Depends(get_indexing_service),
) -> list[DocumentSummary]:
    """Return a summary of every document currently in the index."""
    return indexer.list_documents()


@router.delete(
    "/{document_id}",
    status_code=204,
    summary="Delete a document and its chunks",
)
def delete_document(
    document_id: str,
    indexer: IndexingService = Depends(get_indexing_service),
) -> None:
    """Remove a document's chunks from the index and its upload from disk."""
    if not any(summary.document_id == document_id for summary in indexer.list_documents()):
        raise NotFoundError(detail=f"Document {document_id!r} not found.")
    indexer.delete_document(document_id)


async def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in bounded chunks, failing fast when it exceeds the cap."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise FileSizeError(
                detail=f"File size exceeds the maximum allowed {max_bytes} bytes."
            )
        chunks.append(chunk)
    return b"".join(chunks)
