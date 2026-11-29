"""Async in-memory repository implementations for DocumentStorePort and JobStorePort."""

from __future__ import annotations

import asyncio

from pdf_intel.domain.schemas import DocumentMetadata, ExtractionJob


class InMemoryDocumentStore:
    """Thread/task-safe async document metadata repository."""

    def __init__(self) -> None:
        self._docs: dict[str, DocumentMetadata] = {}
        self._lock = asyncio.Lock()

    async def save(self, document: DocumentMetadata) -> None:
        async with self._lock:
            self._docs[document.doc_id] = document

    async def get(self, doc_id: str) -> DocumentMetadata | None:
        async with self._lock:
            return self._docs.get(doc_id)

    async def list_all(self) -> list[DocumentMetadata]:
        async with self._lock:
            return list(self._docs.values())


class InMemoryJobStore:
    """Thread/task-safe async extraction job state repository."""

    def __init__(self) -> None:
        self._jobs: dict[str, ExtractionJob] = {}
        self._lock = asyncio.Lock()

    async def save(self, job: ExtractionJob) -> None:
        async with self._lock:
            self._jobs[job.job_id] = job

    async def get(self, job_id: str) -> ExtractionJob | None:
        async with self._lock:
            return self._jobs.get(job_id)

    async def list_all(self) -> list[ExtractionJob]:
        async with self._lock:
            return sorted(
                self._jobs.values(),
                key=lambda job: job.created_at,
                reverse=True,
            )
