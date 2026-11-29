"""Unit tests for hierarchical PDF TOC extraction and printed-TOC fallback."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Allow importing scripts/generate_manual.py cleanly in tests
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_manual import generate_banking_manual  # noqa: E402

from pdf_intel.infrastructure.pdf.toc_extractor import (  # noqa: E402
    extract_toc,
    resolve_section_for_page,
)


@pytest.mark.asyncio
async def test_bookmark_toc_extraction_matches_ground_truth(tmp_path: Path) -> None:
    pdf_path, gt_path = generate_banking_manual(tmp_path, target_pages=35, include_bookmarks=True)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    toc = await extract_toc(str(pdf_path))
    assert len(toc) == 6  # Sections 1..6

    flat = {node.section_id: node for root in toc for node in root.flatten()}
    assert "3.1" in flat
    assert "3.2" in flat
    assert "3.3" in flat
    assert "6.1" in flat
    assert "6.5" in flat

    ct_record = gt["records"]["SEPA-CT-01"]
    assert flat["3.1"].start_page == ct_record["start_page"]
    assert flat["3.1"].end_page >= ct_record["end_page"]

    # Deepest section resolution should pick 3.1 rather than parent 3
    assert resolve_section_for_page(toc, ct_record["start_page"]) == "3.1"
    assert resolve_section_for_page(toc, ct_record["end_page"]) == "3.1"


@pytest.mark.asyncio
async def test_printed_toc_fallback_when_bookmarks_missing(tmp_path: Path) -> None:
    pdf_path, gt_path = generate_banking_manual(
        tmp_path,
        target_pages=35,
        filename="SEPA_NoBookmarks.pdf",
        include_bookmarks=False,
    )
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    toc = await extract_toc(str(pdf_path))
    flat = {node.section_id: node for root in toc for node in root.flatten()}

    assert "3" in flat
    assert "3.1" in flat
    assert "6.1" in flat
    assert flat["3.1"].start_page == gt["toc_pages"]["3.1"]
    assert flat["6.1"].start_page == gt["toc_pages"]["6.1"]
