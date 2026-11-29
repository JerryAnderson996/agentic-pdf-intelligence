"""Document ingestion, TOC inspection, table stitching, and hybrid search endpoints."""

from __future__ import annotations

import asyncio
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, ConfigDict, Field

from pdf_intel.agents.planner_agent import (
    build_chunks_from_table,
    resolve_section_id_for_page,
)
from pdf_intel.api.dependencies import AppContainer, get_container
from pdf_intel.core.logging import get_logger
from pdf_intel.domain.schemas import (
    DocumentMetadata,
    ExtractedTable,
    IndexedChunk,
    SearchHit,
    TOCSection,
)
from pdf_intel.infrastructure.llm.provider import (
    RuntimeLLMConfig,
    synthesize_grounded_answer,
)

logger = get_logger(__name__)
router = APIRouter(prefix="/v1/documents", tags=["documents"])

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_APPENDIX_RE = re.compile(r"Appendix\s+[A-Z]", re.IGNORECASE)
_CODE_TOKEN_RE = re.compile(r"\b[A-Z]{2,}[_-][A-Z0-9_-]{2,}\b")


class DocumentIngestResponse(BaseModel):
    """Response returned immediately after PDF upload and TOC hierarchy extraction."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    total_pages: int
    toc: list[TOCSection]


class DocumentSummary(BaseModel):
    """Summary entry for listing ingested documents."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    total_pages: int
    toc_sections: int
    ingested_at: datetime


class DocumentTOCResponse(BaseModel):
    """Response returned for GET /v1/documents/{doc_id}/toc."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    total_pages: int
    toc: list[TOCSection]


class PageRangeRequest(BaseModel):
    """Inclusive 1-based page range selector with optional TOC section shortcut."""

    model_config = ConfigDict(extra="forbid")

    start_page: int | None = Field(default=None, ge=1)
    end_page: int | None = Field(default=None, ge=1)
    section_id: str | None = None


class TableExtractionResponse(BaseModel):
    """Response returned by POST /v1/documents/{doc_id}/tables."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    start_page: int
    end_page: int
    pages_read: int
    tables: list[ExtractedTable]


class PageTextResponse(BaseModel):
    """Response returned by POST /v1/documents/{doc_id}/pages."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    start_page: int
    end_page: int
    pages: dict[str, str]


class DocumentSearchRequest(BaseModel):
    """Hybrid Dense+Sparse RRF search & grounded Q&A request for any uploaded PDF."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    section_id: str | None = None
    start_page: int | None = Field(default=None, ge=1)
    end_page: int | None = Field(default=None, ge=1)
    exact_code_filter: str | None = None
    limit: int = Field(default=8, ge=1, le=20)
    llm_config: RuntimeLLMConfig | None = None


class DocumentSearchResponse(BaseModel):
    """Hybrid search results and grounded answer with exact page provenance."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    query: str
    answer: str
    answer_mode: str
    pages_indexed: int
    total_pages: int
    hits: list[SearchHit]


def _write_bytes_sync(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(data)


def _find_section(toc: list[TOCSection], section_id: str) -> TOCSection | None:
    for root in toc:
        for node in root.flatten():
            if node.section_id == section_id:
                return node
    return None


def _resolve_requested_range(
    doc: DocumentMetadata,
    *,
    section_id: str | None,
    start_page: int | None,
    end_page: int | None,
    default_span: int = 10,
) -> tuple[int, int]:
    if section_id:
        sec = _find_section(doc.toc, section_id)
        if sec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Section '{section_id}' not found in document '{doc.doc_id}'.",
            )
        return sec.start_page, min(doc.total_pages, sec.end_page)

    resolved_start = max(1, min(doc.total_pages, start_page or 1))
    resolved_end = min(
        doc.total_pages,
        end_page if end_page is not None else min(doc.total_pages, resolved_start + default_span - 1),
    )
    if resolved_end < resolved_start:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid page range ({resolved_start}, {resolved_end}): end_page < start_page.",
        )
    return resolved_start, resolved_end


async def _ingest_pdf_bytes(
    *,
    container: AppContainer,
    raw_bytes: bytes,
    original_name: str,
) -> DocumentIngestResponse:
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
    "",
    response_model=list[DocumentSummary],
    status_code=status.HTTP_200_OK,
)
async def list_documents(
    container: Annotated[AppContainer, Depends(get_container)],
) -> list[DocumentSummary]:
    """List all documents ingested in the current service instance."""
    docs = await container.document_store.list_all()
    ordered = sorted(docs, key=lambda d: d.ingested_at, reverse=True)
    return [
        DocumentSummary(
            doc_id=d.doc_id,
            filename=d.filename,
            total_pages=d.total_pages,
            toc_sections=sum(len(root.flatten()) for root in d.toc),
            ingested_at=d.ingested_at,
        )
        for d in ordered
    ]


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

    return await _ingest_pdf_bytes(
        container=container,
        raw_bytes=raw_bytes,
        original_name=file.filename or "document.pdf",
    )


@router.post(
    "/demo",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def load_demo_document(
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentIngestResponse:
    """Load the bundled 120-page synthetic SEPA banking specification PDF for instant testing."""
    repo_root = Path(__file__).resolve().parents[4]
    candidates = [
        Path("evals/fixtures/SEPA_Core_Spec_v2.pdf"),
        repo_root / "evals" / "fixtures" / "SEPA_Core_Spec_v2.pdf",
    ]
    demo_path = next((p for p in candidates if p.exists()), None)
    if demo_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "Demo PDF not found. Generate it with: "
                "uv run python scripts/generate_manual.py --pages 120"
            ),
        )
    raw_bytes = await asyncio.to_thread(demo_path.read_bytes)
    return await _ingest_pdf_bytes(
        container=container,
        raw_bytes=raw_bytes,
        original_name=demo_path.name,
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


@router.post(
    "/{doc_id}/tables",
    response_model=TableExtractionResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_document_tables(
    doc_id: str,
    payload: PageRangeRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> TableExtractionResponse:
    """Extract and stitch multi-page tables across a section or page range of any PDF."""
    doc = await container.document_store.get(doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )
    start_page, end_page = _resolve_requested_range(
        doc,
        section_id=payload.section_id,
        start_page=payload.start_page,
        end_page=payload.end_page,
        default_span=5,
    )
    if (end_page - start_page + 1) > 30:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Table extraction window is capped at 30 pages per request. Select a narrower range or section.",
        )

    tables = await container.pdf_parser.extract_stitched_tables(
        doc.file_path,
        doc_id=doc.doc_id,
        start_page=start_page,
        end_page=end_page,
        toc=doc.toc,
    )
    return TableExtractionResponse(
        doc_id=doc.doc_id,
        start_page=start_page,
        end_page=end_page,
        pages_read=end_page - start_page + 1,
        tables=tables,
    )


@router.post(
    "/{doc_id}/pages",
    response_model=PageTextResponse,
    status_code=status.HTTP_200_OK,
)
async def read_document_pages(
    doc_id: str,
    payload: PageRangeRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> PageTextResponse:
    """Read raw page text for a section or page range (up to 15 pages per preview)."""
    doc = await container.document_store.get(doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )
    start_page, end_page = _resolve_requested_range(
        doc,
        section_id=payload.section_id,
        start_page=payload.start_page,
        end_page=payload.end_page,
        default_span=3,
    )
    clamped_end = min(end_page, start_page + 14)
    raw_pages = await container.pdf_parser.read_page_range(doc.file_path, start_page, clamped_end)
    return PageTextResponse(
        doc_id=doc.doc_id,
        start_page=start_page,
        end_page=clamped_end,
        pages={str(k): v for k, v in raw_pages.items()},
    )


@router.post(
    "/{doc_id}/search",
    response_model=DocumentSearchResponse,
    status_code=status.HTTP_200_OK,
)
async def search_document_hybrid(
    doc_id: str,
    payload: DocumentSearchRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentSearchResponse:
    """Selectively index requested pages/sections into Qdrant Hybrid Store and run RRF Q&A."""
    doc = await container.document_store.get(doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )

    # Determine pages to index selectively: section, custom range, or full document (up to 120 pages)
    if payload.section_id or payload.start_page is not None or payload.end_page is not None:
        start_page, end_page = _resolve_requested_range(
            doc,
            section_id=payload.section_id,
            start_page=payload.start_page,
            end_page=payload.end_page,
            default_span=min(doc.total_pages, 25),
        )
    else:
        start_page = 1
        end_page = min(doc.total_pages, 120)

    already_indexed = container.indexed_pages_by_doc.setdefault(doc.doc_id, set())
    target_pages = set(range(start_page, end_page + 1))
    missing_pages = sorted(target_pages - already_indexed)

    if missing_pages:
        chunks: list[IndexedChunk] = []
        # Group contiguous missing pages into ranges to preserve multi-page table stitching
        ranges: list[tuple[int, int]] = []
        r_start = missing_pages[0]
        r_prev = missing_pages[0]
        for p in missing_pages[1:]:
            if p == r_prev + 1:
                r_prev = p
            else:
                ranges.append((r_start, r_prev))
                r_start = p
                r_prev = p
        ranges.append((r_start, r_prev))

        for rng_start, rng_end in ranges:
            # Extract stitched tables for ranges <= 35 pages; always index page text chunks
            if (rng_end - rng_start + 1) <= 35:
                tables = await container.pdf_parser.extract_stitched_tables(
                    doc.file_path,
                    doc_id=doc.doc_id,
                    start_page=rng_start,
                    end_page=rng_end,
                    toc=doc.toc,
                )
                for tbl in tables:
                    chunks.extend(build_chunks_from_table(tbl, doc.toc))

            page_texts = await container.pdf_parser.read_page_range(
                doc.file_path,
                rng_start,
                rng_end,
            )
            for page_num, text in page_texts.items():
                cleaned = " ".join(text.split())
                if not cleaned:
                    continue
                sec_id = resolve_section_id_for_page(doc.toc, page_num)
                found_codes = list(dict.fromkeys(_CODE_TOKEN_RE.findall(cleaned)))
                app_refs = [m.group(0) for m in _APPENDIX_RE.finditer(cleaned)]
                # Chunk long dense pages into ~1500 char windows with clean section metadata
                step = 1500
                for offset_idx, pos in enumerate(range(0, len(cleaned), step)):
                    segment = cleaned[pos : pos + step]
                    chunks.append(
                        IndexedChunk(
                            chunk_id=f"search-p{page_num}-c{offset_idx}",
                            doc_id=doc.doc_id,
                            section_id=sec_id,
                            page_number=page_num,
                            content_type="text",
                            text=segment,
                            field_codes=list(dict.fromkeys(found_codes + app_refs)),
                            metadata={"page_number": page_num},
                        )
                    )

        if chunks:
            await container.vector_store.upsert_chunks(chunks)
        already_indexed.update(missing_pages)

    hits = await container.vector_store.hybrid_search(
        doc_id=doc.doc_id,
        query=payload.query,
        limit=payload.limit,
        section_id=payload.section_id,
        exact_code_filter=payload.exact_code_filter,
    )

    try:
        answer, answer_mode = await synthesize_grounded_answer(
            query=payload.query,
            hits=hits,
            settings=container.settings,
            runtime_config=payload.llm_config,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return DocumentSearchResponse(
        doc_id=doc.doc_id,
        query=payload.query,
        answer=answer,
        answer_mode=answer_mode,
        pages_indexed=len(already_indexed),
        total_pages=doc.total_pages,
        hits=hits,
    )
