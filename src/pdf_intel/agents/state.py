"""Typed LangGraph AgentState for the multi-agent PDF extraction workflow."""

from __future__ import annotations

from typing import Any, Protocol, TypedDict

from pdf_intel.domain.schemas import JobStatus


class AgentNodeFn(Protocol):
    """Protocol matching LangGraph async StateGraph node callables."""

    async def __call__(self, state: AgentState) -> dict[str, Any]: ...


class AgentState(TypedDict):
    """Explicit strongly-typed state passed between LangGraph nodes."""

    # Request & document context
    doc_id: str
    target_record_type: str
    query: str
    total_pages: int
    toc_tree: list[dict[str, Any]]
    max_retries: int

    # Node 1 & Node 2 outputs
    navigation_plan: dict[str, Any] | None
    indexed_chunks_count: int
    pages_read: list[int]

    # Node 3 & Node 4 extraction + guardrail loop
    candidate_payload: dict[str, Any] | None
    validated_contract: dict[str, Any] | None
    validation_errors: list[str]
    validation_feedback: str | None
    retry_count: int
    status: JobStatus

    # Telemetry & provenance audit trail
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    audit_trace: list[dict[str, Any]]
