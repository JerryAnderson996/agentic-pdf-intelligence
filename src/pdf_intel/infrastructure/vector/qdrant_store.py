"""Qdrant Hybrid Search (Dense + Sparse BM25 + RRF) with in-memory/local/remote support."""

from __future__ import annotations

import asyncio
import math
import re
import uuid
from collections import Counter
from typing import Any

import mmh3
from qdrant_client import QdrantClient, models

from pdf_intel.core.config import Settings
from pdf_intel.core.logging import get_logger
from pdf_intel.domain.ports import EmbeddingProviderPort, SparseVectorData
from pdf_intel.domain.schemas import ContentType, IndexedChunk, SearchHit

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
_SPARSE_VOCAB_SIZE = 262_144
_POINT_NAMESPACE = uuid.UUID("3a19d5be-7a72-4a8e-9b56-0f4bb7811f4c")


class DeterministicHybridEmbedder:
    """Zero-dependency deterministic dense + sparse embedder for fast offline/CI hybrid search.

    - Dense vector: signed feature hashing over normalized words + character 3-grams, L2 normalized.
    - Sparse vector: exact-token & hyphenated code BM25-style log-TF sparse coordinates.
    """

    def __init__(self, dense_dim: int = 384) -> None:
        self._dense_dim = dense_dim

    @property
    def dense_dim(self) -> int:
        return self._dense_dim

    def _tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for match in _TOKEN_RE.findall(text):
            lower = match.lower()
            tokens.append(lower)
            # Also index individual sub-components of hyphenated banking codes (e.g. CT-CCY-13)
            if "-" in lower or "_" in lower:
                for sub in re.split(r"[-_]", lower):
                    if len(sub) >= 2:
                        tokens.append(sub)
        return tokens

    def _embed_dense_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dense_dim
        tokens = self._tokenize(text)
        if not tokens:
            vec[0] = 1.0
            return vec

        for tok in tokens:
            h = mmh3.hash(tok, seed=17, signed=True)
            idx = abs(h) % self._dense_dim
            sign = 1.0 if h >= 0 else -1.0
            vec[idx] += sign * 1.5

            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    gram = tok[i : i + 3]
                    gh = mmh3.hash(gram, seed=43, signed=True)
                    gidx = abs(gh) % self._dense_dim
                    gsign = 1.0 if gh >= 0 else -1.0
                    vec[gidx] += gsign * 0.4

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def _embed_sparse_one(self, text: str) -> SparseVectorData:
        tokens = self._tokenize(text)
        if not tokens:
            return SparseVectorData(indices=[0], values=[1.0])

        counts = Counter(tokens)
        index_weights: dict[int, float] = {}
        for tok, freq in counts.items():
            idx = mmh3.hash(tok, seed=97, signed=False) % _SPARSE_VOCAB_SIZE
            # Boost exact banking code patterns (hyphenated uppercase-like identifiers)
            boost = 2.0 if "-" in tok else 1.0
            weight = boost * (1.0 + math.log(float(freq)))
            index_weights[idx] = index_weights.get(idx, 0.0) + weight

        sorted_items = sorted(index_weights.items(), key=lambda kv: kv[0])
        return SparseVectorData(
            indices=[k for k, _ in sorted_items],
            values=[v for _, v in sorted_items],
        )

    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_dense_one(t) for t in texts]

    async def embed_sparse(self, texts: list[str]) -> list[SparseVectorData]:
        return [self._embed_sparse_one(t) for t in texts]


class FastEmbedHybridEmbedder:
    """Production ONNX FastEmbed dense + BM25 sparse embedder."""

    def __init__(
        self,
        *,
        dense_model: str = "BAAI/bge-small-en-v1.5",
        sparse_model: str = "Qdrant/bm25",
        dense_dim: int = 384,
    ) -> None:
        self._dense_model_name = dense_model
        self._sparse_model_name = sparse_model
        self._dense_dim = dense_dim
        self._dense_model: Any | None = None
        self._sparse_model: Any | None = None

    @property
    def dense_dim(self) -> int:
        return self._dense_dim

    def _ensure_models(self) -> tuple[Any, Any]:
        if self._dense_model is None or self._sparse_model is None:
            from fastembed import SparseTextEmbedding, TextEmbedding

            self._dense_model = TextEmbedding(model_name=self._dense_model_name)
            self._sparse_model = SparseTextEmbedding(model_name=self._sparse_model_name)
        return self._dense_model, self._sparse_model

    def _embed_dense_sync(self, texts: list[str]) -> list[list[float]]:
        dense_model, _ = self._ensure_models()
        return [vec.tolist() for vec in dense_model.embed(texts)]

    def _embed_sparse_sync(self, texts: list[str]) -> list[SparseVectorData]:
        _, sparse_model = self._ensure_models()
        results: list[SparseVectorData] = []
        for sv in sparse_model.embed(texts):
            results.append(
                SparseVectorData(
                    indices=[int(i) for i in sv.indices.tolist()],
                    values=[float(v) for v in sv.values.tolist()],
                )
            )
        return results

    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_dense_sync, texts)

    async def embed_sparse(self, texts: list[str]) -> list[SparseVectorData]:
        return await asyncio.to_thread(self._embed_sparse_sync, texts)


class QdrantHybridStore:
    """Qdrant VectorStorePort with named Dense + Sparse vectors and RRF fusion."""

    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"

    def __init__(
        self,
        *,
        client: QdrantClient,
        embedder: EmbeddingProviderPort,
        collection_name: str = "pdf_intel_hybrid",
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._collection_name = collection_name

    def _ensure_collection_sync(self) -> None:
        if self._client.collection_exists(self._collection_name):
            return
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config={
                self.DENSE_VECTOR_NAME: models.VectorParams(
                    size=self._embedder.dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                self.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        logger.info(
            "qdrant_collection_created",
            collection=self._collection_name,
            dense_dim=self._embedder.dense_dim,
        )

    async def ensure_collection(self) -> None:
        await asyncio.to_thread(self._ensure_collection_sync)

    def _health_check_sync(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception as exc:
            logger.error("qdrant_health_check_failed", error=str(exc))
            return False

    async def health_check(self) -> bool:
        return await asyncio.to_thread(self._health_check_sync)

    async def upsert_chunks(self, chunks: list[IndexedChunk]) -> int:
        if not chunks:
            return 0
        await self.ensure_collection()

        texts = [c.text for c in chunks]
        dense_vectors, sparse_vectors = await asyncio.gather(
            self._embedder.embed_dense(texts),
            self._embedder.embed_sparse(texts),
        )

        points: list[models.PointStruct] = []
        for chunk, dense_vec, sparse_vec in zip(
            chunks, dense_vectors, sparse_vectors, strict=True
        ):
            point_id = str(uuid.uuid5(_POINT_NAMESPACE, f"{chunk.doc_id}:{chunk.chunk_id}"))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        self.DENSE_VECTOR_NAME: dense_vec,
                        self.SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sparse_vec.indices,
                            values=sparse_vec.values,
                        ),
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "section_id": chunk.section_id,
                        "page_number": chunk.page_number,
                        "content_type": chunk.content_type,
                        "text": chunk.text,
                        "field_codes": chunk.field_codes,
                        "metadata": chunk.metadata,
                    },
                )
            )

        await asyncio.to_thread(
            self._client.upsert,
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )
        logger.info(
            "qdrant_chunks_upserted",
            collection=self._collection_name,
            doc_id=chunks[0].doc_id,
            count=len(points),
        )
        return len(points)

    def _build_filter(
        self,
        *,
        doc_id: str,
        section_id: str | None,
        content_type: ContentType | None,
        exact_code_filter: str | None,
    ) -> models.Filter:
        must: list[models.Condition] = [
            models.FieldCondition(
                key="doc_id",
                match=models.MatchValue(value=doc_id),
            )
        ]
        if section_id is not None:
            must.append(
                models.FieldCondition(
                    key="section_id",
                    match=models.MatchValue(value=section_id),
                )
            )
        if content_type is not None:
            must.append(
                models.FieldCondition(
                    key="content_type",
                    match=models.MatchValue(value=content_type),
                )
            )
        if exact_code_filter is not None and exact_code_filter.strip():
            code = exact_code_filter.strip()
            must.append(
                models.Filter(
                    should=[
                        models.FieldCondition(
                            key="field_codes",
                            match=models.MatchAny(any=[code, code.upper()]),
                        ),
                        models.FieldCondition(
                            key="text",
                            match=models.MatchText(text=code),
                        ),
                    ]
                )
            )
        return models.Filter(must=must)

    def _hybrid_query_sync(
        self,
        *,
        dense_vec: list[float],
        sparse_vec: SparseVectorData,
        q_filter: models.Filter,
        limit: int,
    ) -> list[Any]:
        prefetch_limit = max(limit * 3, 20)
        response = self._client.query_points(
            collection_name=self._collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using=self.DENSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                    using=self.SPARSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=q_filter,
            limit=limit,
            with_payload=True,
        )
        return list(response.points)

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
        await self.ensure_collection()

        search_query = f"{query} {exact_code_filter}".strip() if exact_code_filter else query
        dense_list, sparse_list = await asyncio.gather(
            self._embedder.embed_dense([search_query]),
            self._embedder.embed_sparse([search_query]),
        )
        q_filter = self._build_filter(
            doc_id=doc_id,
            section_id=section_id,
            content_type=content_type,
            exact_code_filter=exact_code_filter,
        )

        points = await asyncio.to_thread(
            self._hybrid_query_sync,
            dense_vec=dense_list[0],
            sparse_vec=sparse_list[0],
            q_filter=q_filter,
            limit=limit,
        )

        hits: list[SearchHit] = []
        for point in points:
            payload: dict[str, Any] = dict(point.payload or {})
            raw_content_type = str(payload.get("content_type", "text"))
            typed_content: ContentType = "table" if raw_content_type == "table" else "text"
            hits.append(
                SearchHit(
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    doc_id=str(payload.get("doc_id", doc_id)),
                    section_id=str(payload.get("section_id", "UNKNOWN")),
                    page_number=max(1, int(payload.get("page_number", 1))),
                    content_type=typed_content,
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                    field_codes=[str(c) for c in payload.get("field_codes", [])],
                    metadata=dict(payload.get("metadata", {})),
                )
            )

        logger.info(
            "qdrant_hybrid_search",
            doc_id=doc_id,
            query=query,
            section_id=section_id,
            content_type=content_type,
            exact_code_filter=exact_code_filter,
            hits_returned=len(hits),
        )
        return hits


def create_embedding_provider(settings: Settings) -> EmbeddingProviderPort:
    """Factory creating the configured hybrid embedding provider."""
    if settings.embedding_provider == "fastembed":
        return FastEmbedHybridEmbedder(
            dense_model=settings.dense_embedding_model,
            sparse_model=settings.sparse_embedding_model,
            dense_dim=settings.dense_vector_size,
        )
    return DeterministicHybridEmbedder(dense_dim=settings.dense_vector_size)


def create_qdrant_store(
    settings: Settings,
    embedder: EmbeddingProviderPort | None = None,
) -> QdrantHybridStore:
    """Factory creating a QdrantHybridStore configured for memory, local, or remote mode."""
    resolved_embedder = embedder or create_embedding_provider(settings)
    if settings.qdrant_mode == "memory":
        client = QdrantClient(":memory:")
    elif settings.qdrant_mode == "local":
        client = QdrantClient(path=settings.qdrant_local_path)
    else:
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    return QdrantHybridStore(
        client=client,
        embedder=resolved_embedder,
        collection_name=settings.qdrant_collection_name,
    )
