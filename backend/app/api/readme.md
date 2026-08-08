# api — HTTP layer + dependency-injection container

The only layer that talks to the outside world. It contains the FastAPI
routers (`routes/`) and the **DI container** (`dependencies.py`) that builds
every service once and injects it into route handlers.

This is where the Clean Architecture rule bites: route handlers only call
services — they contain **zero business logic**. An upload route validates the
payload then delegates to `IndexingService`; a search route guards the query
then delegates to `Retriever`. Everything is wired by dependency injection, so
tests override a single provider and the whole stack swaps to fakes.

## Files

### `__init__.py` — package marker
Empty package marker so `app.api` is importable. Removing it breaks
`from app.api... import ...`.

### `dependencies.py` — the DI container
- **Use:** one cached provider per service, exposed as FastAPI dependencies:
  `get_logger`, `get_vector_store`, `get_embedder`, `get_indexing_service`,
  `get_retriever`, `get_guardrails`, `get_llm`, `get_database`,
  `get_chat_memory`, `get_chat_service`, `get_auth_service`, `get_current_user`,
  plus `get_settings`.
- **Why it's here:** services are DI-shaped (`Service(settings, logger, *)`)
  but something must construct them and decide their lifetime. Centralising
  that in one module keeps wiring testable and visible.
- **If missing:** route handlers would have to build services themselves —
  business logic in the API layer, no way to substitute fakes per test, and the
  dependency graph would sprawl.
- **What it contributes:** the single place where the app is "composed". Tests
  override these providers (via `app.dependency_overrides`) to inject fake
  embedders/LLMs and real-but-ephemeral stores.
- **How it works:** `@lru_cache`-style cached functions (each provider caches
  its service in a module-level dict), constructing singletons from `Settings`.
  `get_database` initialises the SQLite schema once. `get_current_user` parses
  the `Authorization: Bearer <token>` header and raises `UnauthorizedError` on
  any failure.
