"""Unit tests for Qdrant Hybrid Search (Dense + Sparse RRF) with metadata filtering."""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient

from pdf_intel.domain.schemas import IndexedChunk
from pdf_intel.infrastructure.vector.qdrant_store import (
    DeterministicHybridEmbedder,
    QdrantHybridStore,
)


@pytest.mark.asyncio
async def test_qdrant_hybrid_rrf_search_and_metadata_filtering() -> None:
    store = QdrantHybridStore(
        client=QdrantClient(":memory:"),
        embedder=DeterministicHybridEmbedder(dense_dim=128),
        collection_name="test_hybrid_rrf",
    )
    await store.ensure_collection()
    assert await store.health_check() is True

    chunks = [
        IndexedChunk(
            chunk_id="c1",
            doc_id="doc-1",
            section_id="3.1",
            page_number=51,
            content_type="table",
            text="CT-CCY-13 | Settlement Currency | Offset 171 | Len 3 | CODE | Appendix A",
            field_codes=["CT-CCY-13"],
            metadata={"table_id": "tbl-p51-0"},
        ),
        IndexedChunk(
            chunk_id="c2",
            doc_id="doc-1",
            section_id="6.1",
            page_number=116,
            content_type="table",
            text="Appendix A — ISO 4217 Settlement Currency Codes: EUR USD GBP CHF SEK NOK DKK PLN",
            field_codes=["EUR", "USD", "GBP", "CHF", "SEK", "NOK", "DKK", "PLN"],
            metadata={"appendix": "Appendix A"},
        ),
        IndexedChunk(
            chunk_id="c3",
            doc_id="doc-1",
            section_id="6.2",
            page_number=117,
            content_type="table",
            text="Appendix B — Charge Bearer & SEPA Purpose Codes: SLEV SHAR DEBT CRED SALA SUPP",
            field_codes=["SLEV", "SHAR", "DEBT", "CRED", "SALA", "SUPP"],
            metadata={"appendix": "Appendix B"},
        ),
        IndexedChunk(
            chunk_id="c4",
            doc_id="doc-2",
            section_id="6.1",
            page_number=10,
            content_type="table",
            text="Appendix A Currency Codes in a different document: JPY AUD",
            field_codes=["JPY", "AUD"],
            metadata={"appendix": "Appendix A"},
        ),
    ]

    upserted = await store.upsert_chunks(chunks)
    assert upserted == 4

    # 1. Hybrid RRF retrieval for Appendix A currency codes scoped to doc-1
    hits = await store.hybrid_search("doc-1", "Appendix A settlement currency codes EUR", limit=3)
    assert len(hits) >= 1
    assert hits[0].chunk_id == "c2"
    assert all(h.doc_id == "doc-1" for h in hits)

    # 2. Exact field code filter isolates CT-CCY-13
    exact_hits = await store.hybrid_search(
        "doc-1",
        "settlement currency",
        exact_code_filter="CT-CCY-13",
        limit=5,
    )
    assert len(exact_hits) == 1
    assert exact_hits[0].chunk_id == "c1"
    assert exact_hits[0].section_id == "3.1"

    # 3. Section filter isolates Appendix B
    sec_hits = await store.hybrid_search(
        "doc-1",
        "charge bearer codes",
        section_id="6.2",
        content_type="table",
        limit=5,
    )
    assert len(sec_hits) == 1
    assert sec_hits[0].chunk_id == "c3"
