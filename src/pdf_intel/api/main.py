"""FastAPI application factory, lifespan management, and health readiness endpoint."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from pdf_intel.api.dependencies import AppContainer, create_app_container, get_container
from pdf_intel.api.routes.documents import router as documents_router
from pdf_intel.api.routes.extractions import router as extractions_router
from pdf_intel.core.config import Settings, get_settings
from pdf_intel.core.logging import configure_logging, get_logger

logger = get_logger(__name__)
_STATIC_DIR = Path(__file__).resolve().parent / "static"


class HealthResponse(BaseModel):
    """Health and readiness probe schema."""

    model_config = ConfigDict(extra="forbid")

    status: str
    qdrant: str
    llm_provider: str
    embedding_provider: str


def create_app(
    settings: Settings | None = None,
    *,
    container: AppContainer | None = None,
) -> FastAPI:
    """Create and configure the Agentic PDF Intelligence FastAPI application."""
    resolved_settings = settings or (container.settings if container is not None else get_settings())
    resolved_container = container or create_app_container(resolved_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved_settings.log_level)
        resolved_settings.upload_dir.mkdir(parents=True, exist_ok=True)
        await resolved_container.vector_store.ensure_collection()
        application.state.container = resolved_container
        logger.info(
            "api_lifespan_started",
            app_env=resolved_settings.app_env,
            qdrant_mode=resolved_settings.qdrant_mode,
            llm_provider=resolved_settings.llm_provider,
            embedding_provider=resolved_settings.embedding_provider,
        )
        try:
            yield
        finally:
            pending = list(resolved_container.background_tasks)
            if pending:
                logger.info("api_lifespan_draining_tasks", count=len(pending))
                await asyncio.gather(*pending, return_exceptions=True)
            logger.info("api_lifespan_stopped")

    application = FastAPI(
        title="Agentic PDF Intelligence API",
        version="0.1.0",
        description=(
            "Asynchronous multi-agent PDF intelligence microservice using TOC-first "
            "hierarchical navigation, Qdrant Hybrid Search (Dense+Sparse RRF), "
            "LangGraph tool-calling extraction, and strict Pydantic v2 guardrails."
        ),
        lifespan=lifespan,
    )
    # Also pre-attach container for ASGI transports that invoke routes without lifespan
    application.state.container = resolved_container

    application.include_router(documents_router)
    application.include_router(extractions_router)

    if _STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    async def serve_web_app() -> FileResponse:
        return FileResponse(path=str(_STATIC_DIR / "index.html"), media_type="text/html")

    @application.get(
        "/v1/health",
        response_model=HealthResponse,
        tags=["health"],
    )
    async def health_check(
        active_container: Annotated[AppContainer, Depends(get_container)],
    ) -> JSONResponse:
        qdrant_ok = await active_container.vector_store.health_check()
        payload = HealthResponse(
            status="ok" if qdrant_ok else "degraded",
            qdrant="ready" if qdrant_ok else "unavailable",
            llm_provider=active_container.settings.llm_provider,
            embedding_provider=active_container.settings.embedding_provider,
        )
        http_status = status.HTTP_200_OK if qdrant_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=http_status, content=payload.model_dump())

    return application


app = create_app()
