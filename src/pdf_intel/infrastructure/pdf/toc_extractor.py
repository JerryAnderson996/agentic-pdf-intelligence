"""Hierarchical PDF Table of Contents extraction with printed-TOC regex fallback."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

import pymupdf

from pdf_intel.core.logging import get_logger
from pdf_intel.domain.schemas import TOCSection

logger = get_logger(__name__)

# Matches numbered section headings such as "3.1 SEPA Credit Transfer"
_SECTION_PREFIX_RE = re.compile(r"^(?P<sec_id>\d+(?:\.\d+)*)\s+(?P<title>.+)$")

# Matches printed TOC lines such as "  3.1 SEPA-CT-01 Layout ........ 51"
_PRINTED_TOC_LINE_RE = re.compile(
    r"^\s*(?P<sec_id>\d+(?:\.\d+)*)\s+(?P<title>.+?)\s*(?:\.{2,}|\u00b7{2,}|\s{2,})\s*(?P<page>\d+)\s*$"
)

# Matches printed appendix TOC lines without numeric prefix, e.g. "Appendix A - Codes .... 116"
_PRINTED_APPENDIX_LINE_RE = re.compile(
    r"^\s*(?P<sec_id>Appendix\s+[A-Z])\s*[\u2014\u2013\-:]?\s*(?P<title>.+?)\s*(?:\.{2,}|\u00b7{2,}|\s{2,})\s*(?P<page>\d+)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class _RawTOCEntry:
    section_id: str
    title: str
    level: int
    start_page: int


def _parse_section_id_and_title(raw_title: str, fallback_index: int, level: int) -> tuple[str, str]:
    cleaned = " ".join(raw_title.split())
    match = _SECTION_PREFIX_RE.match(cleaned)
    if match:
        return match.group("sec_id"), match.group("title").strip()

    appendix_match = re.match(r"^(Appendix\s+[A-Z])\b", cleaned, re.IGNORECASE)
    if appendix_match:
        return appendix_match.group(1), cleaned

    return f"S{level}.{fallback_index}", cleaned


def _extract_raw_from_bookmarks(doc: pymupdf.Document) -> list[_RawTOCEntry]:
    raw_toc = doc.get_toc(simple=True)
    if not raw_toc:
        return []

    total_pages = max(1, int(doc.page_count))
    entries: list[_RawTOCEntry] = []
    for idx, item in enumerate(raw_toc, start=1):
        level = max(1, int(item[0]))
        raw_title = str(item[1]).strip()
        page_num = max(1, min(total_pages, int(item[2])))
        if not raw_title:
            continue
        sec_id, title = _parse_section_id_and_title(raw_title, idx, level)
        entries.append(
            _RawTOCEntry(
                section_id=sec_id,
                title=title,
                level=level,
                start_page=page_num,
            )
        )
    return entries


def _extract_raw_from_printed_toc(doc: pymupdf.Document) -> list[_RawTOCEntry]:
    """Fallback heuristic parser scanning front-matter pages for a printed Table of Contents."""
    total_pages = max(1, int(doc.page_count))
    scan_limit = min(15, total_pages)
    entries: list[_RawTOCEntry] = []
    in_toc_region = False

    for page_idx in range(scan_limit):
        page = doc.load_page(page_idx)  # type: ignore[no-untyped-call]
        text = str(page.get_text("text"))
        lines = text.splitlines()
        page_has_toc_header = any(
            re.search(r"\btable\s+of\s+contents\b|^contents$", line.strip(), re.IGNORECASE)
            for line in lines[:8]
        )
        if page_has_toc_header:
            in_toc_region = True

        if not in_toc_region:
            continue

        matched_on_page = 0
        for line in lines:
            num_match = _PRINTED_TOC_LINE_RE.match(line)
            if num_match:
                sec_id = num_match.group("sec_id")
                title = " ".join(num_match.group("title").split()).rstrip(".")
                page_num = int(num_match.group("page"))
                if 1 <= page_num <= total_pages and title:
                    level = sec_id.count(".") + 1
                    entries.append(
                        _RawTOCEntry(
                            section_id=sec_id,
                            title=title,
                            level=level,
                            start_page=page_num,
                        )
                    )
                    matched_on_page += 1
                continue

            app_match = _PRINTED_APPENDIX_LINE_RE.match(line)
            if app_match:
                sec_id = " ".join(app_match.group("sec_id").split())
                title = " ".join(app_match.group("title").split()).rstrip(".")
                page_num = int(app_match.group("page"))
                if 1 <= page_num <= total_pages and title:
                    entries.append(
                        _RawTOCEntry(
                            section_id=sec_id,
                            title=f"{sec_id} — {title}",
                            level=2,
                            start_page=page_num,
                        )
                    )
                    matched_on_page += 1

        if entries and matched_on_page == 0 and not page_has_toc_header:
            break

    return entries


def _build_toc_tree(raw_entries: list[_RawTOCEntry], total_pages: int) -> list[TOCSection]:
    """Compute accurate [start_page, end_page] bounds and nest into a hierarchical tree."""
    if not raw_entries:
        return [
            TOCSection(
                section_id="1",
                title="Full Document",
                level=1,
                start_page=1,
                end_page=max(1, total_pages),
            )
        ]

    # Pre-compute end_page for each entry based on next peer/ancestor entry
    computed: list[tuple[_RawTOCEntry, int]] = []
    for idx, entry in enumerate(raw_entries):
        end_page = total_pages
        for nxt in raw_entries[idx + 1 :]:
            if nxt.level <= entry.level:
                end_page = (
                    nxt.start_page - 1
                    if nxt.start_page > entry.start_page
                    else entry.start_page
                )
                break
        end_page = max(entry.start_page, min(total_pages, end_page))
        computed.append((entry, end_page))

    roots: list[TOCSection] = []
    stack: list[TOCSection] = []

    for entry, end_page in computed:
        node = TOCSection(
            section_id=entry.section_id,
            title=entry.title,
            level=entry.level,
            start_page=entry.start_page,
            end_page=end_page,
            children=[],
        )
        while stack and stack[-1].level >= node.level:
            stack.pop()

        if stack:
            stack[-1].children.append(node)
        else:
            roots.append(node)
        stack.append(node)

    return roots


def extract_toc_sync(file_path: str) -> tuple[list[TOCSection], int]:
    """Synchronously extract hierarchical TOC sections and total page count."""
    with pymupdf.open(file_path) as doc:  # type: ignore[no-untyped-call]
        total_pages = max(1, int(doc.page_count))
        raw_entries = _extract_raw_from_bookmarks(doc)
        source = "pdf_bookmarks"

        if not raw_entries:
            raw_entries = _extract_raw_from_printed_toc(doc)
            source = "printed_toc_fallback" if raw_entries else "single_root_fallback"

        tree = _build_toc_tree(raw_entries, total_pages)
        logger.info(
            "toc_extracted",
            file_path=file_path,
            total_pages=total_pages,
            toc_source=source,
            root_sections=len(tree),
            total_sections=sum(len(root.flatten()) for root in tree),
        )
        return tree, total_pages


async def extract_toc(file_path: str) -> list[TOCSection]:
    """Non-blocking TOC extraction executing PyMuPDF parsing inside a worker thread."""
    tree, _ = await asyncio.to_thread(extract_toc_sync, file_path)
    return tree


def resolve_section_for_page(toc: list[TOCSection], page_number: int) -> str:
    """Return the deepest section_id covering page_number (or 'UNKNOWN')."""
    best_section_id = "UNKNOWN"
    best_depth = -1
    best_span = 10**9

    for root in toc:
        for node in root.flatten():
            if node.start_page <= page_number <= node.end_page:
                span = node.end_page - node.start_page
                if node.level > best_depth or (node.level == best_depth and span < best_span):
                    best_section_id = node.section_id
                    best_depth = node.level
                    best_span = span
    return best_section_id
