"""LangChain navigation & cross-reference tools bound strictly to domain/ports.py."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from pdf_intel.core.logging import get_logger
from pdf_intel.domain.ports import DocumentStorePort, PDFParserPort, VectorStorePort

logger = get_logger(__name__)


class _GetTocInput(BaseModel):
    doc_id: str = Field(description="Unique document identifier.")


class _PageRangeInput(BaseModel):
    doc_id: str = Field(description="Unique document identifier.")
    start_page: int = Field(ge=1, description="Inclusive 1-based starting page number.")
    end_page: int = Field(ge=1, description="Inclusive 1-based ending page number.")


class _HybridSearchInput(BaseModel):
    doc_id: str = Field(description="Unique document identifier.")
    query: str = Field(min_length=1, description="Semantic and lexical cross-reference query.")
    exact_code_filter: str | None = Field(
        default=None,
        description="Optional exact field code or Appendix identifier filter.",
    )


def build_navigation_tools(
    *,
    document_store: DocumentStorePort,
    pdf_parser: PDFParserPort,
    vector_store: VectorStorePort,
    pages_read_tracker: set[int],
    audit_sink: list[dict[str, Any]],
) -> dict[str, BaseTool]:
    """Construct the 4 structured agent tools with telemetry and provenance tracking."""

    async def _get_toc_tree(doc_id: str) -> str:
        doc = await document_store.get(doc_id)
        if doc is None:
            raise ValueError(f"Document '{doc_id}' not found.")
        payload = [section.model_dump() for section in doc.toc]
        logger.info("agent_tool_call", tool="get_toc_tree", doc_id=doc_id, sections=len(payload))
        audit_sink.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "event": "tool_call",
                "tool": "get_toc_tree",
                "doc_id": doc_id,
                "root_sections": len(payload),
            }
        )
        return json.dumps(payload, ensure_ascii=False)

    async def _read_page_range(doc_id: str, start_page: int, end_page: int) -> str:
        doc = await document_store.get(doc_id)
        if doc is None:
            raise ValueError(f"Document '{doc_id}' not found.")
        pages = await pdf_parser.read_page_range(doc.file_path, start_page, end_page)
        pages_read_tracker.update(pages.keys())
        logger.info(
            "agent_tool_call",
            tool="read_page_range",
            doc_id=doc_id,
            start_page=start_page,
            end_page=end_page,
            pages_returned=len(pages),
        )
        audit_sink.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "event": "tool_call",
                "tool": "read_page_range",
                "doc_id": doc_id,
                "start_page": start_page,
                "end_page": end_page,
            }
        )
        return json.dumps({str(k): v for k, v in pages.items()}, ensure_ascii=False)

    async def _extract_stitched_tables(doc_id: str, start_page: int, end_page: int) -> str:
        doc = await document_store.get(doc_id)
        if doc is None:
            raise ValueError(f"Document '{doc_id}' not found.")
        tables = await pdf_parser.extract_stitched_tables(
            doc.file_path,
            doc_id=doc_id,
            start_page=start_page,
            end_page=end_page,
            toc=doc.toc,
        )
        for p in range(max(1, start_page), min(doc.total_pages, end_page) + 1):
            pages_read_tracker.add(p)

        serialized = [tbl.model_dump() for tbl in tables]
        logger.info(
            "agent_tool_call",
            tool="extract_stitched_tables",
            doc_id=doc_id,
            start_page=start_page,
            end_page=end_page,
            tables_found=len(serialized),
            stitched=sum(1 for t in tables if t.was_stitched),
        )
        audit_sink.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "event": "tool_call",
                "tool": "extract_stitched_tables",
                "doc_id": doc_id,
                "start_page": start_page,
                "end_page": end_page,
                "tables_found": len(serialized),
            }
        )
        return json.dumps(serialized, ensure_ascii=False)

    async def _hybrid_search_cross_ref(
        doc_id: str,
        query: str,
        exact_code_filter: str | None = None,
    ) -> str:
        hits = await vector_store.hybrid_search(
            doc_id=doc_id,
            query=query,
            limit=6,
            exact_code_filter=exact_code_filter,
        )
        serialized = [hit.model_dump() for hit in hits]
        logger.info(
            "agent_tool_call",
            tool="hybrid_search_cross_ref",
            doc_id=doc_id,
            query=query,
            exact_code_filter=exact_code_filter,
            hits_found=len(serialized),
        )
        audit_sink.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "event": "tool_call",
                "tool": "hybrid_search_cross_ref",
                "doc_id": doc_id,
                "query": query,
                "exact_code_filter": exact_code_filter,
                "hits_found": len(serialized),
            }
        )
        return json.dumps(serialized, ensure_ascii=False)

    tools: list[BaseTool] = [
        StructuredTool.from_function(
            coroutine=_get_toc_tree,
            name="get_toc_tree",
            description="Return the hierarchical Table of Contents JSON tree for doc_id.",
            args_schema=_GetTocInput,
        ),
        StructuredTool.from_function(
            coroutine=_read_page_range,
            name="read_page_range",
            description="Read raw page text for an inclusive 1-based [start_page, end_page] range.",
            args_schema=_PageRangeInput,
        ),
        StructuredTool.from_function(
            coroutine=_extract_stitched_tables,
            name="extract_stitched_tables",
            description=(
                "Extract tables across [start_page, end_page], automatically stitching "
                "multi-page continuation tables and inheriting column headers."
            ),
            args_schema=_PageRangeInput,
        ),
        StructuredTool.from_function(
            coroutine=_hybrid_search_cross_ref,
            name="hybrid_search_cross_ref",
            description=(
                "Execute Qdrant Dense+Sparse RRF hybrid search scoped to doc_id to resolve "
                "cross-referenced Appendices or exact field codes."
            ),
            args_schema=_HybridSearchInput,
        ),
    ]
    return {t.name: t for t in tools}
