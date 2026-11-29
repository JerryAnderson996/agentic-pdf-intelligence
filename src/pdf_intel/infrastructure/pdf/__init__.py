"""PDF parsing infrastructure: TOC hierarchy extraction and multi-page table stitching."""

from pdf_intel.infrastructure.pdf.table_parser import PyMuPDFPlumberParser
from pdf_intel.infrastructure.pdf.toc_extractor import (
    extract_toc,
    extract_toc_sync,
    resolve_section_for_page,
)

__all__ = [
    "PyMuPDFPlumberParser",
    "extract_toc",
    "extract_toc_sync",
    "resolve_section_for_page",
]
