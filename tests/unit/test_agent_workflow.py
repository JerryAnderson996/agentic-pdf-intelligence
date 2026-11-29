"""Unit tests for the LangGraph multi-agent extraction workflow and self-correction loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_manual import generate_banking_manual  # noqa: E402

from pdf_intel.agents.graph import AgenticExtractionWorkflow  # noqa: E402
from pdf_intel.domain.schemas import DocumentMetadata  # noqa: E402
from pdf_intel.infrastructure.llm.provider import MockLLMProvider  # noqa: E402
from pdf_intel.infrastructure.pdf.table_parser import PyMuPDFPlumberParser  # noqa: E402
from pdf_intel.infrastructure.repositories import InMemoryDocumentStore  # noqa: E402
from pdf_intel.infrastructure.vector.qdrant_store import (  # noqa: E402
    DeterministicHybridEmbedder,
    QdrantHybridStore,
)


async def _prepare_fixture(tmp_path: Path) -> tuple[InMemoryDocumentStore, PyMuPDFPlumberParser, QdrantHybridStore, dict[str, object]]:
    pdf_path, gt_path = generate_banking_manual(tmp_path, target_pages=60, include_bookmarks=True)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    parser = PyMuPDFPlumberParser()
    toc = await parser.extract_toc(str(pdf_path))
    total_pages = await parser.get_page_count(str(pdf_path))

    doc_store = InMemoryDocumentStore()
    await doc_store.save(
        DocumentMetadata(
            doc_id="doc-sepa-60",
            filename=pdf_path.name,
            file_path=str(pdf_path),
            total_pages=total_pages,
            toc=toc,
        )
    )

    vector_store = QdrantHybridStore(
        client=QdrantClient(":memory:"),
        embedder=DeterministicHybridEmbedder(dense_dim=128),
        collection_name="test_agent_workflow",
    )
    await vector_store.ensure_collection()
    return doc_store, parser, vector_store, gt


@pytest.mark.asyncio
async def test_agent_workflow_happy_path_matches_ground_truth(tmp_path: Path) -> None:
    doc_store, parser, vector_store, gt = await _prepare_fixture(tmp_path)
    workflow = AgenticExtractionWorkflow(
        document_store=doc_store,
        pdf_parser=parser,
        vector_store=vector_store,
        llm_provider=MockLLMProvider(simulate_validation_failure=False),
        max_retries=3,
    )

    result = await workflow.run(
        doc_id="doc-sepa-60",
        target_record_type="SEPA-CT-01",
        query="Extract the full SEPA-CT-01 Credit Transfer record layout with all Appendix codes.",
    )

    assert result.status == "VERIFIED"
    assert result.contract is not None
    assert result.metrics.retry_count == 0
    assert result.contract.validation_attempts == 1
    assert result.validation_errors == []

    # TOC-first navigation should read only target section + appendices (< 25% of 60 pages)
    assert result.metrics.pages_read < result.metrics.total_pages
    assert result.metrics.pages_read_ratio < 0.25

    records = gt["records"]
    assert isinstance(records, dict)
    expected_ct = records["SEPA-CT-01"]
    assert result.contract.total_length == expected_ct["total_length"]
    assert result.contract.record_version == expected_ct["record_version"]
    assert len(result.contract.fields) == expected_ct["field_count"]

    for actual, expected in zip(result.contract.fields, expected_ct["fields"], strict=True):
        assert actual.field_code == expected["field_code"]
        assert actual.start_offset == expected["start_offset"]
        assert actual.length == expected["length"]
        assert actual.data_type == expected["data_type"]
        assert actual.mandatory == expected["mandatory"]
        assert actual.referenced_appendix == expected["referenced_appendix"]
        assert actual.resolved_code_values == expected["resolved_code_values"]
        assert actual.source_page == expected["source_page"]
        assert actual.section_id == expected["section_id"]

    # Audit trail must record all 4 nodes + tool calls
    nodes_seen = {entry.get("node") for entry in result.audit_trace if "node" in entry}
    assert {
        "toc_planner_node",
        "selective_indexer_node",
        "extractor_agent_node",
        "pydantic_guardrail_node",
    }.issubset(nodes_seen)
    tools_seen = {entry.get("tool") for entry in result.audit_trace if entry.get("event") == "tool_call"}
    assert {
        "get_toc_tree",
        "read_page_range",
        "extract_stitched_tables",
        "hybrid_search_cross_ref",
    }.issubset(tools_seen)


@pytest.mark.asyncio
async def test_agent_workflow_self_correction_retry_loop(tmp_path: Path) -> None:
    doc_store, parser, vector_store, _ = await _prepare_fixture(tmp_path)
    workflow = AgenticExtractionWorkflow(
        document_store=doc_store,
        pdf_parser=parser,
        vector_store=vector_store,
        llm_provider=MockLLMProvider(simulate_validation_failure=True),
        max_retries=3,
    )

    result = await workflow.run(
        doc_id="doc-sepa-60",
        target_record_type="SEPA-DD-02",
        query="Extract SEPA-DD-02 direct debit layout and resolve all appendix code tables.",
    )

    assert result.status == "VERIFIED"
    assert result.contract is not None
    assert result.metrics.retry_count == 1
    assert result.contract.validation_attempts == 2
    assert result.validation_errors == []

    guardrail_events = [
        e for e in result.audit_trace if e.get("node") == "pydantic_guardrail_node"
    ]
    assert len(guardrail_events) == 2
    assert guardrail_events[0]["outcome"] == "RETRY_SCHEDULED"
    assert len(guardrail_events[0]["errors"]) >= 1
    assert guardrail_events[1]["outcome"] == "VERIFIED"


@pytest.mark.asyncio
async def test_agent_workflow_fails_closed_after_max_retries(tmp_path: Path) -> None:
    doc_store, parser, vector_store, _ = await _prepare_fixture(tmp_path)
    workflow = AgenticExtractionWorkflow(
        document_store=doc_store,
        pdf_parser=parser,
        vector_store=vector_store,
        llm_provider=MockLLMProvider(always_fail_validation=True),
        max_retries=2,
    )

    result = await workflow.run(
        doc_id="doc-sepa-60",
        target_record_type="ISO-CAMT-053",
        query="Extract ISO-CAMT-053 statement entry layout.",
    )

    assert result.status == "FAILED_VALIDATION"
    assert result.contract is None
    assert result.metrics.retry_count == 2
    assert len(result.validation_errors) >= 1

    guardrail_events = [
        e for e in result.audit_trace if e.get("node") == "pydantic_guardrail_node"
    ]
    assert len(guardrail_events) == 3  # Initial attempt + 2 retries
    assert guardrail_events[-1]["outcome"] == "FAILED_VALIDATION"
