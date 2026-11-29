"""FastAPI dependency injection container bound strictly to domain/ports.py interfaces."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from fastapi import Request

from pdf_intel.agents.graph import AgenticExtractionWorkflow
from pdf_intel.core.config import Settings, get_settings
from pdf_intel.domain.ports import (
    DocumentStorePort,
    JobStorePort,
    LLMProviderPort,
    PDFParserPort,
    VectorStorePort,
)
from pdf_intel.infrastructure.llm.provider import (
    RuntimeLLMConfig,
    create_llm_provider,
    create_runtime_llm_provider,
)
from pdf_intel.infrastructure.pdf.table_parser import PyMuPDFPlumberParser
from pdf_intel.infrastructure.repositories import InMemoryDocumentStore, InMemoryJobStore
from pdf_intel.infrastructure.vector.qdrant_store import create_qdrant_store


@dataclass
class AppContainer:
    """Application dependency graph wired to hexagonal ports."""

    settings: Settings
    document_store: DocumentStorePort
    job_store: JobStorePort
    pdf_parser: PDFParserPort
    vector_store: VectorStorePort
    llm_provider: LLMProviderPort
    workflow: AgenticExtractionWorkflow
    background_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    indexed_pages_by_doc: dict[str, set[int]] = field(default_factory=dict)


def build_workflow_for_request(
    container: AppContainer,
    runtime_config: RuntimeLLMConfig | None,
) -> AgenticExtractionWorkflow:
    """Return the default workflow or a request-scoped workflow with a custom LLM provider."""
    if runtime_config is None:
        return container.workflow

    override_llm = create_runtime_llm_provider(container.settings, runtime_config)
    return AgenticExtractionWorkflow(
        document_store=container.document_store,
        pdf_parser=container.pdf_parser,
        vector_store=container.vector_store,
        llm_provider=override_llm,
        max_retries=container.settings.max_validation_retries,
    )


def create_app_container(
    settings: Settings | None = None,
    *,
    document_store: DocumentStorePort | None = None,
    job_store: JobStorePort | None = None,
    pdf_parser: PDFParserPort | None = None,
    vector_store: VectorStorePort | None = None,
    llm_provider: LLMProviderPort | None = None,
) -> AppContainer:
    """Construct an AppContainer using defaults from Settings or explicit overrides."""
    resolved_settings = settings or get_settings()
    resolved_doc_store = document_store or InMemoryDocumentStore()
    resolved_job_store = job_store or InMemoryJobStore()
    resolved_parser = pdf_parser or PyMuPDFPlumberParser()
    resolved_vector = vector_store or create_qdrant_store(resolved_settings)
    resolved_llm = llm_provider or create_llm_provider(resolved_settings)
    workflow = AgenticExtractionWorkflow(
        document_store=resolved_doc_store,
        pdf_parser=resolved_parser,
        vector_store=resolved_vector,
        llm_provider=resolved_llm,
        max_retries=resolved_settings.max_validation_retries,
    )
    return AppContainer(
        settings=resolved_settings,
        document_store=resolved_doc_store,
        job_store=resolved_job_store,
        pdf_parser=resolved_parser,
        vector_store=resolved_vector,
        llm_provider=resolved_llm,
        workflow=workflow,
    )


def get_container(request: Request) -> AppContainer:
    """Retrieve the active AppContainer from FastAPI app state."""
    container: AppContainer = request.app.state.container
    return container
