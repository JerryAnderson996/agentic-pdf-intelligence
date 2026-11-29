"""Document ingestion and TOC inspection endpoints."""

from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, ConfigDict

from pdf_intel.api.dependencies import AppContainer, get_container
from pdf_intel.core.logging import get_logger
from pdf_intel.domain.schemas import DocumentMetadata, TOCSection

logger = get_logger(__name__)
router = APIRouter(prefix="/v1/documents", tags=["documents"])

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class DocumentIngestResponse(BaseModel):
    """Response returned immediately after PDF upload and TOC hierarchy extraction."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    total_pages: int
    toc: list[TOCSection]


class DocumentTOCResponse(BaseModel):
    """Response returned for GET /v1/documents/{doc_id}/toc."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    total_pages: int
    toc: list[TOCSection]


def _write_bytes_sync(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(data)


@router.post(
    "/ingest",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_document(
    container: Annotated[AppContainer, Depends(get_container)],
    file: Annotated[UploadFile, File(...)],
) -> DocumentIngestResponse:
    """Upload a PDF, extract its TOC hierarchy immediately, and persist metadata."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if not raw_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file: missing %PDF- header signature.",
        )

    original_name = file.filename or "document.pdf"
    safe_name = _SAFE_FILENAME_RE.sub("_", Path(original_name).name) or "document.pdf"
    doc_id = f"doc-{uuid.uuid4().hex[:12]}"
    dest_path = container.settings.upload_dir / f"{doc_id}_{safe_name}"

    await asyncio.to_thread(_write_bytes_sync, dest_path, raw_bytes)

    toc = await container.pdf_parser.extract_toc(str(dest_path))
    total_pages = await container.pdf_parser.get_page_count(str(dest_path))

    metadata = DocumentMetadata(
        doc_id=doc_id,
        filename=original_name,
        file_path=str(dest_path),
        total_pages=total_pages,
        toc=toc,
    )
    await container.document_store.save(metadata)

    logger.info(
        "document_ingested",
        doc_id=doc_id,
        filename=original_name,
        total_pages=total_pages,
        toc_roots=len(toc),
    )

    return DocumentIngestResponse(
        doc_id=doc_id,
        filename=original_name,
        total_pages=total_pages,
        toc=toc,
    )


@router.get(
    "/{doc_id}/toc",
    response_model=DocumentTOCResponse,
    status_code=status.HTTP_200_OK,
)
async def get_document_toc(
    doc_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentTOCResponse:
    """Retrieve the extracted hierarchical TOC tree for an ingested document."""
    doc = await container.document_store.get(doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )
    return DocumentTOCResponse(
        doc_id=doc.doc_id,
        filename=doc.filename,
        total_pages=doc.total_pages,
        toc=doc.toc,
    )
