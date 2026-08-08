# Architecture

## Overview

Production RAG is a layered FastAPI application. Every service follows a strict
shape so the whole stack composes in one DI container and every layer can be
tested in isolation:

```python
Service(settings, logger, *, injectable_factory=None)
```

- `settings` — the typed `Settings` object (from `app/config/settings.py`).
- `logger` — a `structlog.typing.FilteringBoundLogger`.
- `injectable_factory` — a callable the service uses to construct its *heavy*
  dependency (model, HTTP client, vector store). Tests substitute a
  deterministic fake; CI never touches a real model or network.

## Dependency injection

`app/api/dependencies.py` is the composition root. Each provider is `@lru_cache`d
so the app holds exactly one instance per service, and any provider can be
overridden in tests via `app.dependency_overrides`:

```
get_settings        → Settings (pydantic-settings, reads .env)
get_logger          → structlog logger
get_vector_store    → ChromaVectorStore
get_embedder        → EmbeddingService (lazy model)
get_retriever       → Retriever facade (mode = semantic|bm25|hybrid|rerank)
get_guardrails      → Guardrails
get_llm             → LLMService (lazy httpx client)
get_database        → SQLite Database
get_chat_service    → ChatService (wires retriever → prompt → llm → guardrails → memory)
get_indexing_service→ IndexingService (ingest → chunk → embed → store)
get_auth_service    → AuthService (PBKDF2 + JWT)
```

Routes depend on these functions rather than constructing services — routes stay
thin and the composition is testable in one place.

## Lazy heavy dependencies

Importing `app.*` never pulls in torch, sentence-transformers, tiktoken, or
ragas. Each heavy dependency is imported *inside* its loader and cached as a
singleton on first use:

| Service | Module | Lazy import |
| --- | --- | --- |
| `EmbeddingService` | `app/core/embeddings.py` | `sentence_transformers` |
| `Reranker` | `app/retrieval/reranker.py` | `sentence_transformers` (CrossEncoder) |
| `Tokenizer` | `app/core/tokenizer.py` | `tiktoken` |
| `RagasEvaluator` | `app/evaluation/ragas_eval.py` | `ragas` |

This is why the test suite runs with a light install set
(`requirements-dev.txt`) and why `requirements.txt` documents that its heavy
entries are optional at runtime.

## Data flow

**Ingestion:** upload → loader (PDF/DOCX/MD/TXT) → cleaner/parser → page+heading
metadata → chunker → embed (batched, cached) → store in ChromaDB.

**Query:** guard the input → retrieve (mode-dependent, with optional `where`
filter) → rerank → pack chunks into a token-budgeted prompt → LLM → output
guardrails → extract `[n]` citations → persist chat turns to SQLite.

## Error model

Business code raises `AppError` subclasses (`NotFoundError`, `ValidationError`,
`ExternalServiceError`, `ConflictError`, `IngestionError`, `GuardrailError`,
`UnauthorizedError`). Registered handlers in `app/core/exceptions.py` serialize
every failure into a stable envelope:

```json
{"error": {"code": "not_found", "detail": "Document not found."}}
```

Internal details never leak outside `development`.

## Request lifecycle (chat/stream)

`POST /api/v1/chat/stream` returns a Server-Sent Events stream:

1. `{"type": "session", "session_id": "…"}`
2. `{"type": "delta", "content": "…"}` — repeated
3. `{"type": "done", "answer": "…", "citations": […], "used_chunks": n, "total_chunks": n, "latency_ms": n}`

The frontend consumes this directly; nginx `proxy_buffering off` keeps it live.
