"""Node 4 (pydantic_guardrail_node): Strict Pydantic v2 validation + self-correction router."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import ValidationError

from pdf_intel.agents.state import AgentState
from pdf_intel.core.logging import get_logger
from pdf_intel.domain.schemas import RecordLayoutContract
from pdf_intel.domain.validators import (
    extract_validation_error_messages,
    format_validation_errors,
)

logger = get_logger(__name__)


async def pydantic_guardrail_node(state: AgentState) -> dict[str, Any]:
    """Validate candidate JSON against RecordLayoutContract and drive retry/termination."""
    candidate = state["candidate_payload"]
    attempt = state["retry_count"] + 1
    max_retries = state["max_retries"]

    if candidate is None:
        err = "Extractor agent returned no candidate payload."
        audit_entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "node": "pydantic_guardrail_node",
            "attempt": attempt,
            "outcome": "FAILED_VALIDATION",
            "errors": [err],
        }
        return {
            "validated_contract": None,
            "validation_errors": [err],
            "validation_feedback": err,
            "status": "FAILED_VALIDATION",
            "audit_trace": [*state["audit_trace"], audit_entry],
        }

    payload_to_validate = dict(candidate)
    payload_to_validate["validation_attempts"] = attempt

    try:
        verified = RecordLayoutContract.model_validate(
            payload_to_validate,
            context={"total_pages": state["total_pages"]},
        )
        audit_entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "node": "pydantic_guardrail_node",
            "attempt": attempt,
            "outcome": "VERIFIED",
            "field_count": len(verified.fields),
            "total_length": verified.total_length,
        }
        final_trace = [*state["audit_trace"], audit_entry]
        verified_with_trace = verified.model_copy(
            update={"validation_attempts": attempt, "audit_trace": final_trace}
        )
        logger.info(
            "pydantic_guardrail_verified",
            doc_id=state["doc_id"],
            record_type=state["target_record_type"],
            attempt=attempt,
            fields=len(verified.fields),
            total_length=verified.total_length,
        )
        return {
            "validated_contract": verified_with_trace.model_dump(),
            "validation_errors": [],
            "validation_feedback": None,
            "status": "VERIFIED",
            "audit_trace": final_trace,
        }

    except ValidationError as exc:
        error_messages = extract_validation_error_messages(exc)
        repair_prompt = format_validation_errors(exc, attempt=attempt, max_retries=max_retries)

        if state["retry_count"] < max_retries:
            next_retry_count = state["retry_count"] + 1
            audit_entry = {
                "timestamp": datetime.now(UTC).isoformat(),
                "node": "pydantic_guardrail_node",
                "attempt": attempt,
                "outcome": "RETRY_SCHEDULED",
                "next_retry_count": next_retry_count,
                "errors": error_messages,
            }
            logger.warning(
                "pydantic_guardrail_retry",
                doc_id=state["doc_id"],
                record_type=state["target_record_type"],
                attempt=attempt,
                next_retry_count=next_retry_count,
                max_retries=max_retries,
                error_count=len(error_messages),
            )
            return {
                "validated_contract": None,
                "validation_errors": error_messages,
                "validation_feedback": repair_prompt,
                "retry_count": next_retry_count,
                "status": "RUNNING",
                "audit_trace": [*state["audit_trace"], audit_entry],
            }

        # Retry budget exhausted: fail closed and never silently return unvalidated data
        audit_entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "node": "pydantic_guardrail_node",
            "attempt": attempt,
            "outcome": "FAILED_VALIDATION",
            "retry_count": state["retry_count"],
            "max_retries": max_retries,
            "errors": error_messages,
        }
        logger.error(
            "pydantic_guardrail_exhausted",
            doc_id=state["doc_id"],
            record_type=state["target_record_type"],
            attempts=attempt,
            max_retries=max_retries,
            errors=error_messages,
        )
        return {
            "validated_contract": None,
            "validation_errors": error_messages,
            "validation_feedback": repair_prompt,
            "status": "FAILED_VALIDATION",
            "audit_trace": [*state["audit_trace"], audit_entry],
        }


def route_after_guardrail(state: AgentState) -> Literal["retry", "end"]:
    """Conditional edge router deciding whether to self-correct or terminate."""
    if state["status"] == "RUNNING":
        return "retry"
    return "end"
