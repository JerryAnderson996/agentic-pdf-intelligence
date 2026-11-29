"""Strict Pydantic v2 domain contracts for Agentic PDF Intelligence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from pdf_intel.domain.validators import validate_record_layout_invariants

DataType = Literal["AN", "N", "D", "AMT", "CODE"]
ContentType = Literal["table", "text"]
JobStatus = Literal["PENDING", "RUNNING", "VERIFIED", "FAILED_VALIDATION", "ERROR"]


class TOCSection(BaseModel):
    """Hierarchical node in a PDF Table of Contents."""

    model_config = ConfigDict(extra="forbid")

    section_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    level: int = Field(ge=1)
    start_page: int = Field(ge=1)
    end_page: int = Field(ge=1)
    children: list[TOCSection] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_page_order(self) -> TOCSection:
        if self.end_page < self.start_page:
            raise ValueError(
                f"TOCSection '{self.section_id}' end_page ({self.end_page}) "
                f"cannot be less than start_page ({self.start_page})."
            )
        return self

    def flatten(self) -> list[TOCSection]:
        """Return pre-order flat traversal of this section and all descendants."""
        nodes: list[TOCSection] = [self]
        for child in self.children:
            nodes.extend(child.flatten())
        return nodes


class NavigationPlan(BaseModel):
    """TOC-guided extraction plan specifying exact page ranges and cross-reference queries."""

    model_config = ConfigDict(extra="forbid")

    target_sections: list[str] = Field(min_length=1)
    page_ranges: list[tuple[int, int]] = Field(min_length=1)
    cross_ref_queries: list[str] = Field(default_factory=list)
    reasoning: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_page_ranges(self) -> NavigationPlan:
        for start, end in self.page_ranges:
            if start < 1 or end < start:
                raise ValueError(
                    f"Invalid page range ({start}, {end}): requires 1 <= start <= end."
                )
        return self

    def unique_pages(self) -> list[int]:
        """Return sorted deduplicated 1-based page numbers covered by this plan."""
        pages: set[int] = set()
        for start, end in self.page_ranges:
            pages.update(range(start, end + 1))
        return sorted(pages)


class FieldSpec(BaseModel):
    """Single fixed-width field specification with strict provenance and cross-reference metadata."""

    model_config = ConfigDict(extra="forbid")

    field_code: str = Field(pattern=r"^[A-Z][A-Z0-9_-]{1,31}$")
    field_name: str = Field(min_length=1)
    start_offset: int = Field(ge=0)
    length: int = Field(gt=0)
    data_type: DataType
    mandatory: bool
    description: str = Field(min_length=1)
    referenced_appendix: str | None = None
    resolved_code_values: list[str] = Field(default_factory=list)
    source_page: int = Field(ge=1)
    section_id: str = Field(min_length=1)
    table_id: str = Field(min_length=1)

    @field_validator("referenced_appendix", mode="before")
    @classmethod
    def _normalize_optional_appendix(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "" or stripped.lower() in {"none", "n/a", "-"}:
                return None
            return stripped
        return value


class RecordLayoutContract(BaseModel):
    """Verified banking/technical record layout contract enforced by deterministic guardrails."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    record_type: str = Field(min_length=1)
    record_version: str = Field(min_length=1)
    total_length: int = Field(gt=0)
    document_total_pages: int | None = Field(default=None, ge=1)
    fields: list[FieldSpec] = Field(min_length=1)
    validation_attempts: int = Field(default=1, ge=1)
    audit_trace: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enforce_domain_invariants(self, info: ValidationInfo) -> RecordLayoutContract:
        violations = validate_record_layout_invariants(self, info)
        if violations:
            raise ValueError(" | ".join(violations))
        return self


class TableRow(BaseModel):
    """Single row of an extracted PDF table with exact page provenance."""

    model_config = ConfigDict(extra="forbid")

    row_index: int = Field(ge=0)
    source_page: int = Field(ge=1)
    cells: dict[str, str]


class ExtractedTable(BaseModel):
    """Logical table potentially stitched across consecutive PDF pages."""

    model_config = ConfigDict(extra="forbid")

    table_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    headers: list[str] = Field(min_length=1)
    rows: list[TableRow] = Field(default_factory=list)
    start_page: int = Field(ge=1)
    end_page: int = Field(ge=1)
    was_stitched: bool = False
    caption: str | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> ExtractedTable:
        if self.end_page < self.start_page:
            raise ValueError("ExtractedTable end_page cannot precede start_page.")
        return self


class IndexedChunk(BaseModel):
    """Unit indexed into the hybrid vector store with strict document/section metadata."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    content_type: ContentType
    text: str = Field(min_length=1)
    field_codes: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchHit(BaseModel):
    """Hybrid search result returned from Qdrant RRF fusion."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    content_type: ContentType
    text: str
    score: float
    field_codes: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentMetadata(BaseModel):
    """Stored metadata for an ingested PDF document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    total_pages: int = Field(ge=1)
    toc: list[TOCSection] = Field(default_factory=list)
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TokenUsage(BaseModel):
    """Aggregated LLM token telemetry."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ExtractionMetrics(BaseModel):
    """Operational telemetry reported by extraction jobs and benchmarks."""

    model_config = ConfigDict(extra="forbid")

    pages_read: int = Field(default=0, ge=0)
    total_pages: int = Field(default=0, ge=0)
    pages_read_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    retry_count: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class ExtractionJob(BaseModel):
    """Asynchronous extraction job record persisted by JobStorePort."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    target_record_type: str = Field(min_length=1)
    query: str = Field(min_length=1)
    status: JobStatus = "PENDING"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metrics: ExtractionMetrics = Field(default_factory=ExtractionMetrics)
    contract: RecordLayoutContract | None = None
    validation_errors: list[str] = Field(default_factory=list)
    audit_trace: list[dict[str, Any]] = Field(default_factory=list)
    error_message: str | None = None
