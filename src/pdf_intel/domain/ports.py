"""Hexagonal architecture ports (Protocol interfaces) decoupling agents & API from SDKs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pdf_intel.domain.schemas import (
    ContentType,
    DocumentMetadata,
    ExtractedTable,
    ExtractionJob,
    IndexedChunk,
    NavigationPlan,
    SearchHit,
    TOCSection,
    TokenUsage,
)


@dataclass(frozen=True, slots=True)
class SparseVectorData:
    """Sparse BM25/token-frequency vector representation for Qdrant."""

    indices: list[int]
    values: list[float]


@dataclass(frozen=True, slots=True)
class LLMPlanResult:
    """Output of the TOC planning LLM invocation."""

    plan: NavigationPlan
    token_usage: TokenUsage


@dataclass(frozen=True, slots=True)
class LLMExtractionResult:
    """Candidate RecordLayoutContract payload produced by the extractor agent."""

    candidate_payload: dict[str, Any]
    token_usage: TokenUsage
    tool_calls_log: list[dict[str, Any]]


@runtime_checkable
class PDFParserPort(Protocol):
    """Async interface for PDF structure inspection, page reads, and table stitching."""

    async def get_page_count(self, file_path: str) -> int:
        """Return total page count of a PDF file."""
        ...

    async def extract_toc(self, file_path: str) -> list[TOCSection]:
        """Extract hierarchical TOC tree from PDF bookmarks or fallback text TOC."""
        ...

    async def read_page_range(
        self,
        file_path: str,
        start_page: int,
        end_page: int,
    ) -> dict[int, str]:
        """Return 1-based page_number -> extracted text for an inclusive page range."""
        ...

    async def extract_stitched_tables(
        self,
        file_path: str,
        doc_id: str,
        start_page: int,
        end_page: int,
        toc: list[TOCSection] | None = None,
    ) -> list[ExtractedTable]:
        """Extract tables across start_page..end_page, stitching multi-page continuations."""
        ...


@runtime_checkable
class EmbeddingProviderPort(Protocol):
    """Generates both dense semantic vectors and sparse lexical vectors."""

    @property
    def dense_dim(self) -> int:
        """Dimensionality of generated dense vectors."""
        ...

    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        """Generate dense float vectors for a batch of texts."""
        ...

    async def embed_sparse(self, texts: list[str]) -> list[SparseVectorData]:
        """Generate sparse index/weight vectors for lexical BM25-style matching."""
        ...


@runtime_checkable
class VectorStorePort(Protocol):
    """Async interface for Qdrant hybrid indexing and RRF retrieval."""

    async def ensure_collection(self) -> None:
        """Create or verify the underlying hybrid collection."""
        ...

    async def health_check(self) -> bool:
        """Return True if the vector store backend is reachable and ready."""
        ...

    async def upsert_chunks(self, chunks: list[IndexedChunk]) -> int:
        """Index text or table chunks with dense + sparse vectors and return count upserted."""
        ...

    async def hybrid_search(
        self,
        doc_id: str,
        query: str,
        *,
        limit: int = 8,
        section_id: str | None = None,
        content_type: ContentType | None = None,
        exact_code_filter: str | None = None,
    ) -> list[SearchHit]:
        """Run Dense + Sparse Reciprocal Rank Fusion search scoped to a document."""
        ...


@runtime_checkable
class LLMProviderPort(Protocol):
    """Provider-agnostic LLM interface supporting live providers and deterministic mocks."""

    async def plan_navigation(
        self,
        *,
        doc_id: str,
        target_record_type: str,
        query: str,
        toc: list[TOCSection],
        total_pages: int,
    ) -> LLMPlanResult:
        """Inspect ONLY the TOC tree to produce a selective NavigationPlan."""
        ...

    async def extract_record_layout(
        self,
        *,
        doc_id: str,
        target_record_type: str,
        query: str,
        plan: NavigationPlan,
        total_pages: int,
        tools: dict[str, Any],
        validation_feedback: str | None,
        attempt: int,
    ) -> LLMExtractionResult:
        """Invoke navigation/search tools and synthesize a candidate RecordLayoutContract JSON."""
        ...


@runtime_checkable
class DocumentStorePort(Protocol):
    """Repository for ingested document metadata and file locations."""

    async def save(self, document: DocumentMetadata) -> None:
        """Persist document metadata."""
        ...

    async def get(self, doc_id: str) -> DocumentMetadata | None:
        """Fetch document metadata by ID, or None if not found."""
        ...

    async def list_all(self) -> list[DocumentMetadata]:
        """List all ingested documents."""
        ...


@runtime_checkable
class JobStorePort(Protocol):
    """Repository for tracking asynchronous extraction jobs."""

    async def save(self, job: ExtractionJob) -> None:
        """Create or update an extraction job."""
        ...

    async def get(self, job_id: str) -> ExtractionJob | None:
        """Fetch an extraction job by ID, or None if not found."""
        ...

    async def list_all(self) -> list[ExtractionJob]:
        """List all extraction jobs ordered newest first."""
        ...
