"""Unit tests for multi-page table header inheritance and boundary isolation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_manual import generate_banking_manual  # noqa: E402

from pdf_intel.infrastructure.pdf.table_parser import PyMuPDFPlumberParser  # noqa: E402


@pytest.mark.asyncio
async def test_multipage_table_stitching_inherits_headers_across_pages(tmp_path: Path) -> None:
    pdf_path, gt_path = generate_banking_manual(tmp_path, target_pages=35, include_bookmarks=True)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    ct_gt = gt["records"]["SEPA-CT-01"]

    parser = PyMuPDFPlumberParser()
    toc = await parser.extract_toc(str(pdf_path))

    tables = await parser.extract_stitched_tables(
        str(pdf_path),
        doc_id="doc-test",
        start_page=ct_gt["start_page"],
        end_page=ct_gt["end_page"],
        toc=toc,
    )

    assert len(tables) == 1
    stitched = tables[0]
    assert stitched.was_stitched is True
    assert stitched.start_page == ct_gt["start_page"]
    assert stitched.end_page == ct_gt["end_page"]
    assert stitched.end_page > stitched.start_page
    assert stitched.section_id == "3.1"
    assert stitched.headers == [
        "Field Code",
        "Field Name",
        "Offset",
        "Len",
        "Type",
        "Req",
        "Appendix",
        "Description",
    ]
    assert len(stitched.rows) == ct_gt["field_count"] == 36

    # Verify every stitched row preserves exact field_code, offset, length, and page provenance
    for row, expected in zip(stitched.rows, ct_gt["fields"], strict=True):
        assert row.cells["Field Code"] == expected["field_code"]
        assert int(row.cells["Offset"]) == expected["start_offset"]
        assert int(row.cells["Len"]) == expected["length"]
        assert row.cells["Type"] == expected["data_type"]
        assert row.source_page == expected["source_page"]


@pytest.mark.asyncio
async def test_adjacent_record_tables_do_not_merge_across_sections(tmp_path: Path) -> None:
    pdf_path, gt_path = generate_banking_manual(tmp_path, target_pages=35, include_bookmarks=True)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    ct_gt = gt["records"]["SEPA-CT-01"]
    dd_gt = gt["records"]["SEPA-DD-02"]

    parser = PyMuPDFPlumberParser()
    toc = await parser.extract_toc(str(pdf_path))

    tables = await parser.extract_stitched_tables(
        str(pdf_path),
        doc_id="doc-test",
        start_page=ct_gt["start_page"],
        end_page=dd_gt["end_page"],
        toc=toc,
    )

    assert len(tables) == 2
    assert len(tables[0].rows) == ct_gt["field_count"]
    assert tables[0].section_id == "3.1"
    assert len(tables[1].rows) == dd_gt["field_count"]
    assert tables[1].section_id == "3.2"
