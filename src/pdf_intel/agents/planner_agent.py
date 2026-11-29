"""Node 1 (toc_planner_node) and Node 2 (selective_indexer_node) implementations."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from pdf_intel.agents.state import AgentNodeFn, AgentState
from pdf_intel.core.logging import get_logger
from pdf_intel.domain.ports import (
    DocumentStorePort,
    LLMProviderPort,
    PDFParserPort,
    VectorStorePort,
)
from pdf_intel.domain.schemas import ExtractedTable, IndexedChunk, NavigationPlan, TOCSection

logger = get_logger(__name__)

_APPENDIX_RE = re.compile(r"Appendix\s+[A-Z]", re.IGNORECASE)
_CODE_TOKEN_RE = re.compile(r"\b[A-Z]{2,}[_-][A-Z0-9_-]{2,}\b")


def _find_section_by_id(toc: list[TOCSection], section_id: str) -> TOCSection | None:
    for root in toc:
        for node in root.flatten():
            if node.section_id == section_id:
                return node
    return None


def resolve_section_id_for_page(toc: list[TOCSection], page_number: int) -> str:
    best_id = "UNKNOWN"
    best_level = -1
    best_span = 10**9
    for root in toc:
        for node in root.flatten():
            if node.start_page <= page_number <= node.end_page:
                span = node.end_page - node.start_page
                if node.level > best_level or (node.level == best_level and span < best_span):
                    best_id = node.section_id
                    best_level = node.level
                    best_span = span
    return best_id


def build_chunks_from_table(
    table: ExtractedTable,
    toc: list[TOCSection],
) -> list[IndexedChunk]:
    """Convert an extracted (possibly multi-page stitched) table into Qdrant IndexedChunks."""
    section = _find_section_by_id(toc, table.section_id)
    section_title = section.title if section is not None else ""
    appendix_match = _APPENDIX_RE.search(section_title)
    headers_lower = [h.lower() for h in table.headers]

    # Case 1: Appendix code table -> emit a unified high-signal chunk preserving all codes
    if appendix_match is not None or ("code" in headers_lower and "label" in headers_lower):
        appendix_name = appendix_match.group(0) if appendix_match else section_title or table.section_id
        codes: list[str] = []
        lines: list[str] = [f"{appendix_name} ({section_title})"]
        for row in table.rows:
            code_val = row.cells.get("Code", "").strip().upper()
            if code_val:
                codes.append(code_val)
            line = " | ".join(f"{k}: {v}" for k, v in row.cells.items() if v)
            lines.append(line)

        return [
            IndexedChunk(
                chunk_id=f"{table.table_id}-appendix",
                doc_id=table.doc_id,
                section_id=table.section_id,
                page_number=table.start_page,
                content_type="table",
                text="\n".join(lines),
                field_codes=codes,
                metadata={
                    "table_id": table.table_id,
                    "appendix": appendix_name,
                    "start_page": table.start_page,
                    "end_page": table.end_page,
                    "was_stitched": table.was_stitched,
                },
            )
        ]

    # Case 2: Record layout table -> emit one chunk per field row for fine-grained exact-code lookup
    chunks: list[IndexedChunk] = []
    for row in table.rows:
        field_code = row.cells.get("Field Code", "").strip().upper()
        codes_list = [field_code] if field_code else []
        appendix_ref = row.cells.get("Appendix", "").strip()
        if appendix_ref and appendix_ref not in {"-", "N/A", "None"}:
            codes_list.append(appendix_ref)

        row_text = " | ".join(f"{k}: {v}" for k, v in row.cells.items() if v)
        if not row_text:
            continue
        chunks.append(
            IndexedChunk(
                chunk_id=f"{table.table_id}-row-{row.row_index}",
                doc_id=table.doc_id,
                section_id=table.section_id,
                page_number=row.source_page,
                content_type="table",
                text=row_text,
                field_codes=codes_list,
                metadata={
                    "table_id": table.table_id,
                    "row_index": row.row_index,
                    "was_stitched": table.was_stitched,
                },
            )
        )
    return chunks


def make_toc_planner_node(
    llm_provider: LLMProviderPort,
) -> AgentNodeFn:
    """Create Node 1: inspects ONLY the document TOC tree to emit a NavigationPlan."""

    async def toc_planner_node(state: AgentState) -> dict[str, Any]:
        toc_sections = [TOCSection.model_validate(item) for item in state["toc_tree"]]
        plan_result = await llm_provider.plan_navigation(
            doc_id=state["doc_id"],
            target_record_type=state["target_record_type"],
            query=state["query"],
            toc=toc_sections,
            total_pages=state["total_pages"],
        )
        plan = plan_result.plan
        usage = plan_result.token_usage

        audit_entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "node": "toc_planner_node",
            "target_sections": plan.target_sections,
            "page_ranges": [list(r) for r in plan.page_ranges],
            "planned_pages_count": len(plan.unique_pages()),
            "total_pages": state["total_pages"],
            "tokens_used": usage.total_tokens,
            "reasoning": plan.reasoning,
        }
        logger.info(
            "toc_planner_completed",
            doc_id=state["doc_id"],
            target_record_type=state["target_record_type"],
            target_sections=plan.target_sections,
            planned_pages=len(plan.unique_pages()),
            total_pages=state["total_pages"],
            tokens=usage.total_tokens,
        )

        return {
            "navigation_plan": plan.model_dump(),
            "prompt_tokens": state["prompt_tokens"] + usage.prompt_tokens,
            "completion_tokens": state["completion_tokens"] + usage.completion_tokens,
            "total_tokens": state["total_tokens"] + usage.total_tokens,
            "audit_trace": [*state["audit_trace"], audit_entry],
            "status": "RUNNING",
        }

    return toc_planner_node


def make_selective_indexer_node(
    *,
    document_store: DocumentStorePort,
    pdf_parser: PDFParserPort,
    vector_store: VectorStorePort,
) -> AgentNodeFn:
    """Create Node 2: parses ONLY planned page ranges and indexes them into Qdrant Hybrid Store."""

    async def selective_indexer_node(state: AgentState) -> dict[str, Any]:
        if state["navigation_plan"] is None:
            raise ValueError("selective_indexer_node requires a NavigationPlan from Node 1.")

        plan = NavigationPlan.model_validate(state["navigation_plan"])
        doc = await document_store.get(state["doc_id"])
        if doc is None:
            raise ValueError(f"Document '{state['doc_id']}' not found during selective indexing.")

        all_chunks: list[IndexedChunk] = []
        pages_read: set[int] = set(state["pages_read"])
        stitched_count = 0

        for start_page, end_page in plan.page_ranges:
            tables = await pdf_parser.extract_stitched_tables(
                doc.file_path,
                doc_id=doc.doc_id,
                start_page=start_page,
                end_page=end_page,
                toc=doc.toc,
            )
            stitched_count += sum(1 for t in tables if t.was_stitched)
            for table in tables:
                all_chunks.extend(build_chunks_from_table(table, doc.toc))

            page_texts = await pdf_parser.read_page_range(doc.file_path, start_page, end_page)
            for page_num, text in page_texts.items():
                pages_read.add(page_num)
                cleaned = " ".join(text.split())
                if not cleaned:
                    continue
                sec_id = resolve_section_id_for_page(doc.toc, page_num)
                found_codes = list(dict.fromkeys(_CODE_TOKEN_RE.findall(cleaned)))
                appendix_refs = [m.group(0) for m in _APPENDIX_RE.finditer(cleaned)]
                all_chunks.append(
                    IndexedChunk(
                        chunk_id=f"page-{page_num}-text",
                        doc_id=doc.doc_id,
                        section_id=sec_id,
                        page_number=page_num,
                        content_type="text",
                        text=cleaned[:4000],
                        field_codes=list(dict.fromkeys(found_codes + appendix_refs)),
                        metadata={"page_number": page_num},
                    )
                )

        indexed_count = await vector_store.upsert_chunks(all_chunks)
        audit_entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "node": "selective_indexer_node",
            "page_ranges": [list(r) for r in plan.page_ranges],
            "pages_indexed": len(pages_read),
            "chunks_indexed": indexed_count,
            "stitched_tables": stitched_count,
        }
        logger.info(
            "selective_indexing_completed",
            doc_id=doc.doc_id,
            pages_indexed=len(pages_read),
            total_pages=doc.total_pages,
            chunks_indexed=indexed_count,
            stitched_tables=stitched_count,
        )

        return {
            "indexed_chunks_count": indexed_count,
            "pages_read": sorted(pages_read),
            "audit_trace": [*state["audit_trace"], audit_entry],
        }

    return selective_indexer_node
