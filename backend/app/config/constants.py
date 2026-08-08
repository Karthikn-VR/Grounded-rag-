"""Static application constants.

Values that are environment-agnostic and never change at runtime live here.
Anything that can differ per deployment belongs in :mod:`app.config.settings`.
"""

from __future__ import annotations

APP_NAME = "Production RAG"
APP_DESCRIPTION = "Production-grade Retrieval-Augmented Generation platform."
APP_VERSION = "0.1.0"

API_V1_PREFIX = "/api/v1"

# Logging
LOG_FORMAT_CONSOLE = "console"
LOG_FORMAT_JSON = "json"

# Ingestion defaults (consumed by later phases)
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 100

# Retrieval defaults (consumed by later phases)
DEFAULT_TOP_K = 5
DEFAULT_HYBRID_CANDIDATES = 20

# Retrieval strategies selectable via ``retrieval_mode``.
RETRIEVAL_MODE_SEMANTIC = "semantic"
RETRIEVAL_MODE_BM25 = "bm25"
RETRIEVAL_MODE_HYBRID = "hybrid"
RETRIEVAL_MODE_RERANK = "rerank"

# BM25 keyword retrieval (Okapi BM25 parameters)
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

# Hybrid retrieval (reciprocal rank fusion)
DEFAULT_RRF_K = 60

# Cross-encoder reranking
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_RERANKER_BATCH_SIZE = 32

# Prompt assembly
DEFAULT_MAX_CONTEXT_TOKENS = 4096

# Guardrails
DEFAULT_MAX_INPUT_CHARS = 12000
DEFAULT_MAX_OUTPUT_CHARS = 8000

# Chat memory
DEFAULT_CHAT_HISTORY_TURNS = 10

# Database
DEFAULT_DATABASE_PATH = "./data/rag.db"

# Uploads
DEFAULT_UPLOADS_DIR = "./data/uploads"

# Auth
DEFAULT_PBKDF2_ITERATIONS = 600_000

# Evaluation
DEFAULT_BENCHMARK_REPORT_DIR = "./data/evaluation"

# Embeddings
DEFAULT_EMBEDDING_CACHE_SIZE = 4096

# Uploads
MAX_UPLOAD_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB

SUPPORTED_INGESTION_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt", ".docx"}
