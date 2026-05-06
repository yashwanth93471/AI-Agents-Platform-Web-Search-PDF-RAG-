"""Centralized application settings.

All configuration is loaded from environment variables (or a local `.env`
file in development). Pydantic validates types and provides defaults.
Modules should import the singleton `settings` rather than reading os.environ
directly.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- Application ----
    app_name: str = "AI Agents Platform"
    app_env: Literal["development", "staging", "production"] = "development"
    app_version: str = "1.1.0"
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    # ---- API server ----
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ---- LLM ----
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    llm_request_timeout: int = 60

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    # ---- Web search ----
    tavily_api_key: str | None = None
    search_max_results: int = 5
    search_timeout: int = 20

    # ---- Embeddings ----
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    embedding_batch_size: int = 32

    # ---- Vector store ----
    vector_store: Literal["faiss"] = "faiss"
    vector_store_dir: Path = Field(default=Path("./data/vector_store"))
    vector_top_k: int = 5

    # ---- Chunking ----
    chunk_size: int = 800
    chunk_overlap: int = 120
    min_chunk_chars: int = 80

    # ---- Uploads ----
    upload_dir: Path = Field(default=Path("./uploads"))
    max_pdf_size_mb: int = 25

    # ---- Reliability features ----
    citation_threshold: float = 0.3
    rate_limit_search_per_minute: int = 60
    rate_limit_ask_per_minute: int = 60
    rate_limit_upload_per_minute: int = 10
    rate_limit_enabled: bool = True

    # ---- Startup behaviour ----
    strict_startup_checks: bool = True

    @field_validator("vector_store_dir", "upload_dir", mode="before")
    @classmethod
    def _coerce_path(cls, v: str | Path) -> Path:
        return Path(v).expanduser().resolve()

    @field_validator("chunk_overlap")
    @classmethod
    def _validate_overlap(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 800)
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v

    @field_validator("citation_threshold")
    @classmethod
    def _validate_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("citation_threshold must be in [0, 1]")
        return v

    @property
    def max_pdf_size_bytes(self) -> int:
        return self.max_pdf_size_mb * 1024 * 1024

    def ensure_dirs(self) -> None:
        """Create runtime directories if they don't exist."""
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings singleton."""
    return Settings()


settings = get_settings()
