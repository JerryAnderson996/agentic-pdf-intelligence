"""Unit tests for strict Pydantic v2 domain schemas and deterministic validators."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from pdf_intel.domain.schemas import (
    FieldSpec,
    NavigationPlan,
    RecordLayoutContract,
    TOCSection,
)
from pdf_intel.domain.validators import (
    extract_validation_error_messages,
    format_validation_errors,
)


def _valid_fields() -> list[dict[str, Any]]:
    return [
        {
            "field_code": "SEPA-HDR-01",
            "field_name": "Record Identifier",
            "start_offset": 0,
            "length": 4,
            "data_type": "AN",
            "mandatory": True,
            "description": "Fixed record header identifier.",
            "referenced_appendix": None,
            "resolved_code_values": [],
            "source_page": 22,
            "section_id": "3.1",
            "table_id": "tbl-p22-0",
        },
        {
            "field_code": "SEPA-CCY-02",
            "field_name": "Settlement Currency",
            "start_offset": 4,
            "length": 3,
            "data_type": "CODE",
            "mandatory": True,
            "description": "ISO 4217 currency code.",
            "referenced_appendix": "Appendix A",
            "resolved_code_values": ["EUR", "USD", "GBP", "CHF"],
            "source_page": 22,
            "section_id": "3.1",
            "table_id": "tbl-p22-0",
        },
        {
            "field_code": "SEPA-AMT-03",
            "field_name": "Instructed Amount",
            "start_offset": 7,
            "length": 15,
            "data_type": "AMT",
            "mandatory": True,
            "description": "Amount in minor currency units.",
            "referenced_appendix": "-",
            "resolved_code_values": [],
            "source_page": 23,
            "section_id": "3.1",
            "table_id": "tbl-p22-0",
        },
    ]


def _valid_contract_payload() -> dict[str, Any]:
    return {
        "document_id": "doc-sepa-v2",
        "record_type": "SEPA-CT-01",
        "record_version": "2.0",
        "total_length": 22,
        "document_total_pages": 120,
        "fields": _valid_fields(),
        "validation_attempts": 1,
        "audit_trace": [{"event": "extracted", "node": "extractor_agent"}],
    }


def test_valid_record_layout_contract_passes() -> None:
    contract = RecordLayoutContract.model_validate(
        _valid_contract_payload(),
        context={"total_pages": 120},
    )
    assert contract.total_length == 22
    assert len(contract.fields) == 3
    # Dash sentinel is normalized to None
    assert contract.fields[2].referenced_appendix is None


def test_duplicate_field_code_rejected() -> None:
    payload = _valid_contract_payload()
    payload["fields"][1]["field_code"] = "SEPA-HDR-01"

    with pytest.raises(ValidationError) as exc_info:
        RecordLayoutContract.model_validate(payload, context={"total_pages": 120})

    msg = str(exc_info.value)
    assert "Duplicate field_code" in msg
    assert "SEPA-HDR-01" in msg


def test_non_contiguous_offset_gap_and_overlap_rejected() -> None:
    gap_payload = _valid_contract_payload()
    gap_payload["fields"][1]["start_offset"] = 6  # gap of 2 bytes (expected 4)

    with pytest.raises(ValidationError) as gap_exc:
        RecordLayoutContract.model_validate(gap_payload, context={"total_pages": 120})
    assert "gap of 2 byte(s)" in str(gap_exc.value)

    overlap_payload = _valid_contract_payload()
    overlap_payload["fields"][2]["start_offset"] = 5  # overlap of 2 bytes (expected 7)

    with pytest.raises(ValidationError) as overlap_exc:
        RecordLayoutContract.model_validate(overlap_payload, context={"total_pages": 120})
    assert "overlap of 2 byte(s)" in str(overlap_exc.value)


def test_first_field_nonzero_start_offset_rejected() -> None:
    payload = _valid_contract_payload()
    payload["fields"][0]["start_offset"] = 1
    payload["fields"][1]["start_offset"] = 5
    payload["fields"][2]["start_offset"] = 8

    with pytest.raises(ValidationError) as exc_info:
        RecordLayoutContract.model_validate(payload, context={"total_pages": 120})
    assert "must start at byte offset 0" in str(exc_info.value)


def test_total_length_mismatch_rejected() -> None:
    payload = _valid_contract_payload()
    payload["total_length"] = 99

    with pytest.raises(ValidationError) as exc_info:
        RecordLayoutContract.model_validate(payload, context={"total_pages": 120})
    assert "does not match declared total_length (99)" in str(exc_info.value)


def test_source_page_exceeding_document_bounds_rejected() -> None:
    payload = _valid_contract_payload()
    payload["fields"][2]["source_page"] = 150

    with pytest.raises(ValidationError) as exc_info:
        RecordLayoutContract.model_validate(payload, context={"total_pages": 120})
    assert "exceeds document total pages (120)" in str(exc_info.value)


def test_unresolved_referenced_appendix_rejected() -> None:
    payload = _valid_contract_payload()
    payload["fields"][1]["resolved_code_values"] = []

    with pytest.raises(ValidationError) as exc_info:
        RecordLayoutContract.model_validate(payload, context={"total_pages": 120})
    assert "references 'Appendix A' but has empty resolved_code_values" in str(exc_info.value)


def test_field_code_regex_and_extra_forbid() -> None:
    bad_field = _valid_fields()[0]
    bad_field["field_code"] = "lowercase-bad"
    with pytest.raises(ValidationError):
        FieldSpec.model_validate(bad_field)

    extra_field = _valid_fields()[0]
    extra_field["unexpected_key"] = "forbidden"
    with pytest.raises(ValidationError):
        FieldSpec.model_validate(extra_field)


def test_multiple_violations_collected_and_formatted_for_repair() -> None:
    payload = _valid_contract_payload()
    payload["total_length"] = 30
    payload["fields"][1]["start_offset"] = 5
    payload["fields"][1]["resolved_code_values"] = []
    payload["fields"][2]["source_page"] = 500

    with pytest.raises(ValidationError) as exc_info:
        RecordLayoutContract.model_validate(payload, context={"total_pages": 120})

    messages = extract_validation_error_messages(exc_info.value)
    assert len(messages) >= 1
    repair_prompt = format_validation_errors(exc_info.value, attempt=1, max_retries=3)
    assert "gap of 1 byte(s)" in repair_prompt
    assert "does not match declared total_length (30)" in repair_prompt
    assert "resolved_code_values" in repair_prompt
    assert "exceeds document total pages (120)" in repair_prompt


def test_toc_section_tree_and_navigation_plan() -> None:
    child = TOCSection(
        section_id="3.1",
        title="SEPA Credit Transfer Layout",
        level=2,
        start_page=20,
        end_page=24,
    )
    root = TOCSection(
        section_id="3",
        title="Record Layouts",
        level=1,
        start_page=20,
        end_page=40,
        children=[child],
    )
    assert [s.section_id for s in root.flatten()] == ["3", "3.1"]

    with pytest.raises(ValidationError):
        TOCSection(section_id="bad", title="Bad", level=1, start_page=10, end_page=5)

    plan = NavigationPlan(
        target_sections=["3.1", "A"],
        page_ranges=[(20, 22), (22, 24), (110, 111)],
        cross_ref_queries=["Appendix A currency codes"],
        reasoning="Section 3.1 defines SEPA-CT-01; Appendix A defines currency codes.",
    )
    assert plan.unique_pages() == [20, 21, 22, 23, 24, 110, 111]

    with pytest.raises(ValidationError):
        NavigationPlan(
            target_sections=["3.1"],
            page_ranges=[(25, 20)],
            reasoning="Invalid inverted range.",
        )
