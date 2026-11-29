"""Node 3 (extractor_agent_node): Multi-step tool-calling extraction & cross-ref resolution."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pdf_intel.agents.state import AgentNodeFn, AgentState
from pdf_intel.agents.tools import build_navigation_tools
from pdf_intel.core.logging import get_logger
from pdf_intel.domain.ports import (
    DocumentStorePort,
    LLMProviderPort,
    PDFParserPort,
    VectorStorePort,
)
from pdf_intel.domain.schemas import NavigationPlan

logger = get_logger(__name__)


def make_extractor_agent_node(
    *,
    document_store: DocumentStorePort,
    pdf_parser: PDFParserPort,
    vector_store: VectorStorePort,
    llm_provider: LLMProviderPort,
) -> AgentNodeFn:
    """Create Node 3: tool-calling agent producing candidate RecordLayoutContract JSON."""

    async def extractor_agent_node(state: AgentState) -> dict[str, Any]:
        if state["navigation_plan"] is None:
            raise ValueError("extractor_agent_node requires a NavigationPlan.")

        plan = NavigationPlan.model_validate(state["navigation_plan"])
        attempt = state["retry_count"] + 1
        pages_tracker: set[int] = set(state["pages_read"])
        tool_audit_sink: list[dict[str, Any]] = []

        tools = build_navigation_tools(
            document_store=document_store,
            pdf_parser=pdf_parser,
            vector_store=vector_store,
            pages_read_tracker=pages_tracker,
            audit_sink=tool_audit_sink,
        )

        result = await llm_provider.extract_record_layout(
            doc_id=state["doc_id"],
            target_record_type=state["target_record_type"],
            query=state["query"],
            plan=plan,
            total_pages=state["total_pages"],
            tools=tools,
            validation_feedback=state["validation_feedback"],
            attempt=attempt,
        )

        usage = result.token_usage
        node_audit: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "node": "extractor_agent_node",
            "attempt": attempt,
            "is_retry": state["validation_feedback"] is not None,
            "tool_calls": len(result.tool_calls_log),
            "tokens_used": usage.total_tokens,
            "candidate_field_count": len(result.candidate_payload.get("fields", [])),
        }
        logger.info(
            "extractor_agent_completed",
            doc_id=state["doc_id"],
            record_type=state["target_record_type"],
            attempt=attempt,
            tool_calls=len(result.tool_calls_log),
            tokens=usage.total_tokens,
        )

        return {
            "candidate_payload": result.candidate_payload,
            "pages_read": sorted(pages_tracker),
            "prompt_tokens": state["prompt_tokens"] + usage.prompt_tokens,
            "completion_tokens": state["completion_tokens"] + usage.completion_tokens,
            "total_tokens": state["total_tokens"] + usage.total_tokens,
            "audit_trace": [*state["audit_trace"], *tool_audit_sink, node_audit],
        }

    return extractor_agent_node
