"""Asynchronous extraction job submission, listing, and status polling endpoints."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from pdf_intel.api.dependencies import (
    AppContainer,
    build_workflow_for_request,
    get_container,
)
from pdf_intel.core.logging import get_logger
from pdf_intel.domain.schemas import ExtractionJob, ExtractionMetrics, JobStatus
from pdf_intel.infrastructure.llm.provider import RuntimeLLMConfig

logger = get_logger(__name__)
router = APIRouter(prefix="/v1/extractions", tags=["extractions"])


class ExtractionCreateRequest(BaseModel):
    """Payload to trigger an asynchronous multi-agent extraction job."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    target_record_type: str = Field(min_length=1)
    query: str = Field(min_length=1)
    llm_config: RuntimeLLMConfig | None = None


class ExtractionCreateResponse(BaseModel):
    """Immediate 202 Accepted response returning the background job identifier."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    doc_id: str
    target_record_type: str
    status: JobStatus


async def _run_extraction_background(
    container: AppContainer,
    job_id: str,
    runtime_config: RuntimeLLMConfig | None,
) -> None:
    """Execute the LangGraph workflow asynchronously and persist verified results & telemetry."""
    job = await container.job_store.get(job_id)
    if job is None:
        return

    running_job = job.model_copy(
        update={
            "status": "RUNNING",
            "updated_at": datetime.now(UTC),
        }
    )
    await container.job_store.save(running_job)

    try:
        workflow = build_workflow_for_request(container, runtime_config)
        result = await workflow.run(
            doc_id=running_job.doc_id,
            target_record_type=running_job.target_record_type,
            query=running_job.query,
        )
        finished_job = running_job.model_copy(
            update={
                "status": result.status,
                "updated_at": datetime.now(UTC),
                "metrics": result.metrics,
                "contract": result.contract,
                "validation_errors": result.validation_errors,
                "audit_trace": result.audit_trace,
                "error_message": None,
            }
        )
        await container.job_store.save(finished_job)
        logger.info(
            "extraction_job_completed",
            job_id=job_id,
            doc_id=running_job.doc_id,
            status=result.status,
            pages_read=result.metrics.pages_read,
            total_pages=result.metrics.total_pages,
            retry_count=result.metrics.retry_count,
            latency_ms=result.metrics.latency_ms,
        )
    except Exception as exc:
        logger.exception("extraction_job_failed", job_id=job_id, error=str(exc))
        failed_job = running_job.model_copy(
            update={
                "status": "ERROR",
                "updated_at": datetime.now(UTC),
                "error_message": str(exc),
            }
        )
        await container.job_store.save(failed_job)


@router.get(
    "",
    response_model=list[ExtractionJob],
    status_code=status.HTTP_200_OK,
)
async def list_extraction_jobs(
    container: Annotated[AppContainer, Depends(get_container)],
) -> list[ExtractionJob]:
    """List recent extraction jobs ordered newest first."""
    return await container.job_store.list_all()


@router.post(
    "",
    response_model=ExtractionCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_extraction(
    payload: ExtractionCreateRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> ExtractionCreateResponse:
    """Trigger an asynchronous LangGraph multi-agent extraction job."""
    doc = await container.document_store.get(payload.doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{payload.doc_id}' not found.",
        )

    # Validate runtime LLM config eagerly before queueing background job
    if payload.llm_config is not None:
        try:
            build_workflow_for_request(container, payload.llm_config)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    job_id = f"job-{uuid.uuid4().hex[:12]}"
    job = ExtractionJob(
        job_id=job_id,
        doc_id=payload.doc_id,
        target_record_type=payload.target_record_type,
        query=payload.query,
        status="PENDING",
        metrics=ExtractionMetrics(total_pages=doc.total_pages),
    )
    await container.job_store.save(job)

    task = asyncio.create_task(
        _run_extraction_background(container, job_id, payload.llm_config),
        name=f"extraction-{job_id}",
    )
    container.background_tasks.add(task)
    task.add_done_callback(container.background_tasks.discard)

    logger.info(
        "extraction_job_queued",
        job_id=job_id,
        doc_id=payload.doc_id,
        target_record_type=payload.target_record_type,
        runtime_provider=payload.llm_config.provider if payload.llm_config else container.settings.llm_provider,
    )
    return ExtractionCreateResponse(
        job_id=job_id,
        doc_id=payload.doc_id,
        target_record_type=payload.target_record_type,
        status="PENDING",
    )


@router.get(
    "/{job_id}",
    response_model=ExtractionJob,
    status_code=status.HTTP_200_OK,
)
async def get_extraction_job(
    job_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> ExtractionJob:
    """Poll job status, execution metrics, audit trail, and verified RecordLayoutContract."""
    job = await container.job_store.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Extraction job '{job_id}' not found.",
        )
    return job
