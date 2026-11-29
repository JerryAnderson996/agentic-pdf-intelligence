"""Layout-aware multi-page PDF table extraction with header inheritance and stitching."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

import pdfplumber
import pymupdf

from pdf_intel.core.logging import get_logger
from pdf_intel.domain.schemas import ExtractedTable, TableRow, TOCSection
from pdf_intel.infrastructure.pdf.toc_extractor import (
    extract_toc_sync,
    resolve_section_for_page,
)

logger = get_logger(__name__)

_HEADER_KEYWORDS: frozenset[str] = frozenset(
    {
        "field",
        "code",
        "name",
        "offset",
        "len",
        "length",
        "type",
        "req",
        "required",
        "mandatory",
        "appendix",
        "description",
        "label",
        "active",
        "format",
        "position",
        "bytes",
        "status",
    }
)

_FIELD_CODE_RE = re.compile(r"^[A-Z]{2,}[_-][A-Z0-9_-]{2,}$")


@dataclass
class _WorkingTable:
    table_id: str
    doc_id: str
    section_id: str
    headers: list[str]
    start_page: int
    end_page: int
    rows: list[TableRow] = field(default_factory=list)
    was_stitched: bool = False

    def to_schema(self) -> ExtractedTable:
        return ExtractedTable(
            table_id=self.table_id,
            doc_id=self.doc_id,
            section_id=self.section_id,
            headers=self.headers,
            rows=self.rows,
            start_page=self.start_page,
            end_page=self.end_page,
            was_stitched=self.was_stitched,
        )


def _clean_cell(cell: str | None) -> str:
    if cell is None:
        return ""
    return " ".join(cell.replace("\n", " ").split())


def _normalize_row(raw_row: list[str | None]) -> list[str]:
    return [_clean_cell(c) for c in raw_row]


def _header_keyword_score(row: list[str]) -> float:
    """Return fraction of non-empty cells containing common tabular header keywords."""
    non_empty = [c for c in row if c]
    if not non_empty:
        return 0.0
    hits = 0
    for cell in non_empty:
        tokens = set(re.findall(r"[a-z]+", cell.lower()))
        if tokens & _HEADER_KEYWORDS:
            hits += 1
    return hits / len(non_empty)


def _is_likely_header_row(row: list[str]) -> bool:
    """Heuristically distinguish a column header row from a data row."""
    non_empty = [c for c in row if c]
    if not non_empty:
        return False

    # Data rows in record layout tables typically start with a field code or contain numeric offsets
    first = non_empty[0]
    if _FIELD_CODE_RE.match(first):
        return False

    numeric_cells = sum(1 for c in non_empty if c.isdigit())
    if numeric_cells >= 2:
        return False

    return _header_keyword_score(non_empty) >= 0.45


def _rows_equal_headers(row: list[str], headers: list[str]) -> bool:
    if len(row) != len(headers):
        return False
    return all(a.strip().lower() == b.strip().lower() for a, b in zip(row, headers, strict=True))


def _section_starts_on_page(toc: list[TOCSection], page_number: int) -> bool:
    for root in toc:
        for node in root.flatten():
            if node.start_page == page_number:
                return True
    return False


def _make_unique_headers(raw_headers: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result: list[str] = []
    for idx, header in enumerate(raw_headers):
        base = header if header else f"col_{idx}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        result.append(base if count == 0 else f"{base}_{count + 1}")
    return result


def extract_stitched_tables_sync(
    file_path: str,
    doc_id: str,
    start_page: int,
    end_page: int,
    toc: list[TOCSection] | None = None,
) -> list[ExtractedTable]:
    """Extract tables in [start_page, end_page] and stitch multi-page continuations.

    Detects continuation fragments when a table on page `p` has the same column count as
    the trailing table on page `p - 1`, lives in the same TOC section, and either omits
    headers (data row at index 0) or repeats the exact parent header row.
    """
    toc_tree = toc if toc is not None else extract_toc_sync(file_path)[0]
    completed: list[_WorkingTable] = []
    active: _WorkingTable | None = None

    with pdfplumber.open(file_path) as pdf:
        total_pages = len(pdf.pages)
        clamped_start = max(1, start_page)
        clamped_end = min(total_pages, end_page)

        for page_num in range(clamped_start, clamped_end + 1):
            page = pdf.pages[page_num - 1]
            raw_tables = page.extract_tables() or []
            current_section = resolve_section_for_page(toc_tree, page_num)
            new_section_here = _section_starts_on_page(toc_tree, page_num)

            if not raw_tables:
                if active is not None:
                    completed.append(active)
                    active = None
                continue

            for tbl_idx, raw_table in enumerate(raw_tables):
                cleaned_rows = [
                    _normalize_row(r)
                    for r in raw_table
                    if r and any(_clean_cell(c) for c in r)
                ]
                if not cleaned_rows:
                    continue

                first_row = cleaned_rows[0]
                col_count = len(first_row)

                can_stitch = (
                    active is not None
                    and tbl_idx == 0
                    and active.end_page == page_num - 1
                    and len(active.headers) == col_count
                    and (active.section_id == current_section or not new_section_here)
                )

                is_repeated_header = bool(
                    can_stitch and active is not None and _rows_equal_headers(first_row, active.headers)
                )
                is_headerless_continuation = bool(
                    can_stitch and not _is_likely_header_row(first_row)
                )

                if active is not None and (is_repeated_header or is_headerless_continuation):
                    data_rows = cleaned_rows[1:] if is_repeated_header else cleaned_rows
                    for row in data_rows:
                        row_cells = dict(zip(active.headers, row, strict=True))
                        active.rows.append(
                            TableRow(
                                row_index=len(active.rows),
                                source_page=page_num,
                                cells=row_cells,
                            )
                        )
                    active.end_page = page_num
                    active.was_stitched = True
                    logger.debug(
                        "table_page_stitched",
                        doc_id=doc_id,
                        table_id=active.table_id,
                        stitched_page=page_num,
                        repeated_header=is_repeated_header,
                        rows_added=len(data_rows),
                    )
                    continue

                # Close previous table and begin a new logical table
                if active is not None:
                    completed.append(active)

                headers = _make_unique_headers(first_row)
                data_rows = cleaned_rows[1:]
                table_id = f"tbl-p{page_num}-{tbl_idx}"
                working = _WorkingTable(
                    table_id=table_id,
                    doc_id=doc_id,
                    section_id=current_section,
                    headers=headers,
                    start_page=page_num,
                    end_page=page_num,
                )
                for row in data_rows:
                    # Pad/truncate defensively if pdfplumber returns jagged cell width
                    padded = row + [""] * max(0, len(headers) - len(row))
                    row_cells = dict(zip(headers, padded[: len(headers)], strict=True))
                    working.rows.append(
                        TableRow(
                            row_index=len(working.rows),
                            source_page=page_num,
                            cells=row_cells,
                        )
                    )
                active = working

    if active is not None:
        completed.append(active)

    tables = [t.to_schema() for t in completed]
    logger.info(
        "tables_extracted",
        doc_id=doc_id,
        start_page=start_page,
        end_page=end_page,
        table_count=len(tables),
        stitched_tables=sum(1 for t in tables if t.was_stitched),
    )
    return tables


def read_page_range_sync(file_path: str, start_page: int, end_page: int) -> dict[int, str]:
    """Synchronously read raw text for inclusive 1-based page range [start_page, end_page]."""
    pages: dict[int, str] = {}
    with pymupdf.open(file_path) as doc:  # type: ignore[no-untyped-call]
        total_pages = max(1, int(doc.page_count))
        clamped_start = max(1, start_page)
        clamped_end = min(total_pages, end_page)
        for page_num in range(clamped_start, clamped_end + 1):
            page = doc.load_page(page_num - 1)
            pages[page_num] = str(page.get_text("text"))
    logger.info(
        "page_range_read",
        file_path=file_path,
        start_page=start_page,
        end_page=end_page,
        pages_count=len(pages),
    )
    return pages


def get_page_count_sync(file_path: str) -> int:
    """Return total page count of a PDF file."""
    with pymupdf.open(file_path) as doc:  # type: ignore[no-untyped-call]
        return int(doc.page_count)


class PyMuPDFPlumberParser:
    """Concrete async PDFParserPort backed by PyMuPDF and pdfplumber via asyncio.to_thread."""

    async def get_page_count(self, file_path: str) -> int:
        return await asyncio.to_thread(get_page_count_sync, file_path)

    async def extract_toc(self, file_path: str) -> list[TOCSection]:
        tree, _ = await asyncio.to_thread(extract_toc_sync, file_path)
        return tree

    async def read_page_range(
        self,
        file_path: str,
        start_page: int,
        end_page: int,
    ) -> dict[int, str]:
        return await asyncio.to_thread(read_page_range_sync, file_path, start_page, end_page)

    async def extract_stitched_tables(
        self,
        file_path: str,
        doc_id: str,
        start_page: int,
        end_page: int,
        toc: list[TOCSection] | None = None,
    ) -> list[ExtractedTable]:
        return await asyncio.to_thread(
            extract_stitched_tables_sync,
            file_path,
            doc_id,
            start_page,
            end_page,
            toc,
        )
