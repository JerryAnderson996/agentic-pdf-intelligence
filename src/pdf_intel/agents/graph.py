"""LangGraph StateGraph orchestration wiring the 4-node agentic extraction loop."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from pdf_intel.agents.extractor_agent import make_extractor_agent_node
from pdf_intel.agents.planner_agent import (
    make_selective_indexer_node,
    make_toc_planner_node,
)
from pdf_intel.agents.state import AgentState
from pdf_intel.agents.validator_node import pydantic_guardrail_node, route_after_guardrail
from pdf_intel.core.logging import get_logger
from pdf_intel.domain.ports import (
    DocumentStorePort,
    LLMProviderPort,
    PDFParserPort,
    VectorStorePort,
)
from pdf_intel.domain.schemas import (
    ExtractionMetrics,
    JobStatus,
    NavigationPlan,
    RecordLayoutContract,
    TokenUsage,
)

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class WorkflowExecutionResult:
    """Typed output of an end-to-end LangGraph extraction execution."""

    status: JobStatus
    contract: RecordLayoutContract | None
    navigation_plan: NavigationPlan | None
    metrics: ExtractionMetrics
    validation_errors: list[str]
    audit_trace: list[dict[str, Any]]


def build_extraction_graph(
    *,
    document_store: DocumentStorePort,
    pdf_parser: PDFParserPort,
    vector_store: VectorStorePort,
    llm_provider: LLMProviderPort,
) -> Any:
    """Compile the 4-node LangGraph StateGraph with conditional self-correction retry edge."""
    graph: StateGraph[AgentState] = StateGraph(AgentState)

    graph.add_node("toc_planner_node", make_toc_planner_node(llm_provider))
    graph.add_node(
        "selective_indexer_node",
        make_selective_indexer_node(
            document_store=document_store,
            pdf_parser=pdf_parser,
            vector_store=vector_store,
        ),
    )
    graph.add_node(
        "extractor_agent_node",
        make_extractor_agent_node(
            document_store=document_store,
            pdf_parser=pdf_parser,
            vector_store=vector_store,
            llm_provider=llm_provider,
        ),
    )
    graph.add_node("pydantic_guardrail_node", pydantic_guardrail_node)

    graph.add_edge(START, "toc_planner_node")
    graph.add_edge("toc_planner_node", "selective_indexer_node")
    graph.add_edge("selective_indexer_node", "extractor_agent_node")
    graph.add_edge("extractor_agent_node", "pydantic_guardrail_node")
    graph.add_conditional_edges(
        "pydantic_guardrail_node",
        route_after_guardrail,
        {
            "retry": "extractor_agent_node",
            "end": END,
        },
    )
    return graph.compile()


class AgenticExtractionWorkflow:
    """High-level async runner executing the compiled LangGraph workflow with telemetry."""

    def __init__(
        self,
        *,
        document_store: DocumentStorePort,
        pdf_parser: PDFParserPort,
        vector_store: VectorStorePort,
        llm_provider: LLMProviderPort,
        max_retries: int = 3,
    ) -> None:
        self._document_store = document_store
        self._max_retries = max_retries
        self._compiled_graph = build_extraction_graph(
            document_store=document_store,
            pdf_parser=pdf_parser,
            vector_store=vector_store,
            llm_provider=llm_provider,
        )

    async def run(
        self,
        *,
        doc_id: str,
        target_record_type: str,
        query: str,
    ) -> WorkflowExecutionResult:
        """Run TOC planning -> selective indexing -> extraction -> Pydantic guardrail."""
        doc = await self._document_store.get(doc_id)
        if doc is None:
            raise ValueError(f"Document '{doc_id}' not found.")

        initial_state: AgentState = {
            "doc_id": doc.doc_id,
            "target_record_type": target_record_type,
            "query": query,
            "total_pages": doc.total_pages,
            "toc_tree": [section.model_dump() for section in doc.toc],
            "max_retries": self._max_retries,
            "navigation_plan": None,
            "indexed_chunks_count": 0,
            "pages_read": [],
            "candidate_payload": None,
            "validated_contract": None,
            "validation_errors": [],
            "validation_feedback": None,
            "retry_count": 0,
            "status": "RUNNING",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "audit_trace": [],
        }

        t0 = time.perf_counter()
        final_state: AgentState = await self._compiled_graph.ainvoke(initial_state)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        pages_read_count = len(set(final_state["pages_read"]))
        pages_ratio = round(
            min(1.0, pages_read_count / max(1, doc.total_pages)),
            4,
        )
        metrics = ExtractionMetrics(
            pages_read=pages_read_count,
            total_pages=doc.total_pages,
            pages_read_ratio=pages_ratio,
            token_usage=TokenUsage(
                prompt_tokens=final_state["prompt_tokens"],
                completion_tokens=final_state["completion_tokens"],
                total_tokens=final_state["total_tokens"],
            ),
            retry_count=final_state["retry_count"],
            latency_ms=latency_ms,
        )

        verified_contract = (
            RecordLayoutContract.model_validate(
                final_state["validated_contract"],
                context={"total_pages": doc.total_pages},
            )
            if final_state["validated_contract"] is not None
            else None
        )
        nav_plan = (
            NavigationPlan.model_validate(final_state["navigation_plan"])
            if final_state["navigation_plan"] is not None
            else None
        )

        logger.info(
            "workflow_execution_finished",
            doc_id=doc.doc_id,
            record_type=target_record_type,
            status=final_state["status"],
            pages_read=pages_read_count,
            total_pages=doc.total_pages,
            retry_count=final_state["retry_count"],
            total_tokens=final_state["total_tokens"],
            latency_ms=latency_ms,
        )

        return WorkflowExecutionResult(
            status=final_state["status"],
            contract=verified_contract,
            navigation_plan=nav_plan,
            metrics=metrics,
            validation_errors=list(final_state["validation_errors"]),
            audit_trace=list(final_state["audit_trace"]),
        )
