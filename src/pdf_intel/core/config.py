"""Application settings managed via pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "agentic-pdf-intelligence"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    upload_dir: Path = Path("data/uploads")

    # LLM Provider
    llm_provider: Literal["mock", "openai", "gemini", "ollama"] = "mock"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"

    # Qdrant Vector Store
    qdrant_mode: Literal["memory", "local", "remote"] = "memory"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_local_path: str = ".qdrant_local"
    qdrant_collection_name: str = "pdf_intel_hybrid"

    # Embeddings
    embedding_provider: Literal["deterministic", "fastembed"] = "deterministic"
    dense_embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_embedding_model: str = "Qdrant/bm25"
    dense_vector_size: int = Field(default=384, ge=32, le=4096)

    # Agent Guardrails
    max_validation_retries: int = Field(default=3, ge=0, le=10)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton of application settings."""
    return Settings()
