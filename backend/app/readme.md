# app — the backend application package

The whole FastAPI backend, organised into single-responsibility packages. The
import paths read like a table of contents for the RAG pipeline:

- `config/` — settings, constants, structured logging
- `core/` — infrastructure: exceptions, embeddings, LLM, prompts, tokenizer, security
- `ingestion/` — loaders, cleaner, parser, metadata, chunker, indexing
- `vectorstore/` — the storage contract + ChromaDB implementation
- `retrieval/` — semantic / BM25 / hybrid (RRF) / rerank strategies + facade
- `chat/` — guardrails, citations, memory, multi-turn orchestration
- `database/` — SQLite persistence for chat sessions/messages
- `evaluation/` — RAGAS-style metrics, RAGAS wrapper, benchmarks
- `models/` — Pydantic/dataclass domain models
- `auth/` — JWT + account service
- `api/` — FastAPI routers + the dependency-injection container
- `main.py` — the application entrypoint

The architecture is **Clean Architecture-lite**: packages depend inward, the
`api/` layer only knows about services via DI, and no business logic lives in a
route handler.

## Files

### `main.py` — FastAPI application entrypoint
- **Use:** builds the app via the `create_app()` factory and exports a
  module-level `app` ASGI object for `uvicorn app.main:app`.
- **Why it's here:** every process needs one place that wires configuration,
  middleware, exception handlers, and routers together.
- **If missing:** nothing can boot; uvicorn, tests, and the Docker CMD all fail.
- **What it contributes:** the composition root. It configures structlog,
  CORS, registers the domain-error exception handlers, mounts the routers under
  `settings.api_v1_prefix`, and protects everything except `/health` and
  `/auth/token` behind `Depends(get_current_user)`.
- **How it works:** a factory (not a module-global graph) so tests and multiple
  deployments can construct independent app instances with their own
  configuration. Swagger/ReDoc are only mounted in non-production environments.

### `__init__.py` — package marker
- **Use:** makes `app` a Python package.
- **Why it's here:** required for the `pythonpath = .` import layout used by
  pytest and uvicorn.
- **If missing:** `import app...` would fail.
- **What it contributes:** nothing functionally — it is the packaging
  boilerplate every subpackage repeats. Deliberately empty (no re-exports) so
  `app` itself is not an import surface.
