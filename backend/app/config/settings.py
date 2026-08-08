"""Application settings.

All configuration is loaded from environment variables, with optional defaults
pulled from the repository-root ``.env`` file. Settings are consumed everywhere
through the cached :func:`get_settings` dependency so no module ever reads
``os.environ`` directly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config.constants import (
    DEFAULT_BENCHMARK_REPORT_DIR,
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_CHAT_HISTORY_TURNS,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATABASE_PATH,
    DEFAULT_EMBEDDING_CACHE_SIZE,
    DEFAULT_HYBRID_CANDIDATES,
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_INPUT_CHARS,
    DEFAULT_MAX_OUTPUT_CHARS,
    DEFAULT_PBKDF2_ITERATIONS,
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    DEFAULT_UPLOADS_DIR,
    LOG_FORMAT_CONSOLE,
    MAX_UPLOAD_SIZE_BYTES,
    RETRIEVAL_MODE_SEMANTIC,
)

# backend/app/config/settings.py -> parents[3] is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed, environment-driven application configuration."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Core
    app_name: str = "Production RAG"
    app_env: str = Field(default="development", description="development | staging | production")
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    log_format: str = LOG_FORMAT_CONSOLE
    secret_key: str = "change-me"
    access_token_expire_minutes: int = 60
    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    # LLM
    llm_provider: str = "omnirouter"
    llm_base_url: str = "https://your-omnirouter-endpoint/v1"
    llm_api_key: str = ""
    llm_model: str = "qwen3-coder"
    llm_temperature: float = 0.0
    llm_request_timeout_seconds: float = 60.0
    llm_max_retries: int = 3

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 32
    embedding_cache_size: int = Field(
        default=DEFAULT_EMBEDDING_CACHE_SIZE,
        description="Maximum number of text->vector entries cached in memory.",
    )
    embedding_normalize: bool = Field(
        default=True,
        description="L2-normalize embeddings (correct for cosine similarity).",
    )

    # Ingestion
    max_upload_bytes: int = Field(
        default=MAX_UPLOAD_SIZE_BYTES,
        description="Maximum accepted document size in bytes.",
    )
    uploads_dir: str = Field(
        default=DEFAULT_UPLOADS_DIR,
        description="Directory where uploaded source files are stored.",
    )

    # Chunking
    chunk_size: int = Field(
        default=DEFAULT_CHUNK_SIZE,
        description="Target chunk size in characters.",
    )
    chunk_overlap: int = Field(
        default=DEFAULT_CHUNK_OVERLAP,
        description="Overlap between consecutive chunks in characters.",
    )
    chunk_preserve_pages: bool = Field(
        default=True,
        description="Keep chunks within a single page when chunking.",
    )

    # Vector store
    vector_store: str = "chroma"
    vector_collection: str = Field(
        default="documents",
        description="Default collection name for ingested chunks.",
    )
    chroma_distance: str = Field(
        default="cosine",
        description="Distance metric for Chroma collections (cosine|l2|ip).",
    )
    chroma_dir: str = "./chroma_db"
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    qdrant_url: str = ""
    qdrant_api_key: str = ""

    # Retrieval
    retrieval_mode: str = Field(
        default=RETRIEVAL_MODE_SEMANTIC,
        description="Retrieval strategy: semantic | bm25 | hybrid.",
    )
    default_top_k: int = Field(
        default=DEFAULT_TOP_K,
        description="Default number of chunks returned per retrieval call.",
        ge=1,
    )
    bm25_k1: float = Field(
        default=DEFAULT_BM25_K1,
        description="BM25 term-frequency saturation parameter.",
    )
    bm25_b: float = Field(
        default=DEFAULT_BM25_B,
        description="BM25 document-length normalization parameter.",
    )
    hybrid_candidates: int = Field(
        default=DEFAULT_HYBRID_CANDIDATES,
        description="Candidates fetched from each backend before RRF fusion.",
        ge=1,
    )
    rrf_k: float = Field(
        default=DEFAULT_RRF_K,
        description="Reciprocal rank fusion constant: score contribution of rank r is 1/(rrf_k + r).",
    )
    reranker_model: str = Field(
        default=DEFAULT_RERANKER_MODEL,
        description="Cross-encoder model used to re-rank retrieved candidates.",
    )
    reranker_batch_size: int = Field(
        default=DEFAULT_RERANKER_BATCH_SIZE,
        description="Batch size for cross-encoder (query, candidate) scoring.",
        ge=1,
    )

    # Prompt assembly
    max_context_tokens: int = Field(
        default=DEFAULT_MAX_CONTEXT_TOKENS,
        description="Token budget for packing retrieved chunks into a prompt context window.",
        ge=1,
    )
    max_input_chars: int = Field(
        default=DEFAULT_MAX_INPUT_CHARS,
        description="Maximum accepted length of a user query in characters.",
        ge=1,
    )
    max_output_chars: int = Field(
        default=DEFAULT_MAX_OUTPUT_CHARS,
        description="Maximum accepted length of an assistant reply in characters.",
        ge=1,
    )

    # Database
    database_path: str = Field(
        default=DEFAULT_DATABASE_PATH,
        description="Path to the SQLite database file (':memory:' for ephemeral).",
    )
    chat_history_turns: int = Field(
        default=DEFAULT_CHAT_HISTORY_TURNS,
        description="Most recent user/assistant turns fed into the prompt as conversation history.",
        ge=1,
    )

    # Auth
    auth_username: str = Field(
        default="admin",
        description="Username of the single configured account.",
    )
    auth_password: str = Field(
        default="admin",
        description="Password for the configured account (override in production).",
    )
    auth_pbkdf2_iterations: int = Field(
        default=DEFAULT_PBKDF2_ITERATIONS,
        description="PBKDF2 iterations for password hashing.",
        ge=1,
    )

    # API
    api_v1_prefix: str = "/api/v1"

    # Evaluation
    benchmark_report_dir: str = Field(
        default=DEFAULT_BENCHMARK_REPORT_DIR,
        description="Directory where benchmark reports are written.",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Return CORS origins as a list (comma-separated in ``.env``)."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance (used as a FastAPI dependency)."""
    return Settings()
