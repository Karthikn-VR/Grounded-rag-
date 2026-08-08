# api/routes — FastAPI routers

One router per resource. Each is a thin adapter: **parse request → validate →
call a service → serialise response**. Errors are raised as domain exceptions
and turned into the `{"error": {"code", "detail"}}` envelope by the global
handlers in `app/core/exceptions.py`.

The routers mounted in `main.py` are: health, auth (public); documents, search,
chat (protected by `Depends(get_current_user)`).

## Files

### `__init__.py` — package marker
Empty; required for `app.api.routes` to be importable.

### `health.py` — liveness probe (`GET /health`)
- **Use:** returns static service metadata (`status`, `service`, `version`,
  `environment`, `timestamp`).
- **Why it's here:** load balancers, orchestrators, and Docker healthchecks
  need a cheap, always-safe endpoint. Deliberately no dependency checks so it
  can never fail spuriously.
- **If missing:** compose healthcheck, deploy validation, and any uptime
  monitoring break.
- **What it contributes:** the "is the process alive" signal the whole
  deployment story hangs off (`depends_on: service_healthy`).
- **How it works:** a sync route returning a Pydantic `HealthResponse`, logging
  `health_check_requested`. Public.

### `auth.py` — login (`POST /auth/token`)
- **Use:** exchanges credentials for a JWT bearer token.
- **Why it's here:** the single public auth entry point; everything else except
  health is behind `get_current_user`.
- **If missing:** no way to obtain a token → the entire protected API is
  unusable.
- **What it contributes:** the frontend login flow and the bearer-token model.
- **How it works:** `AuthService.authenticate()` (constant-time, with a dummy
  hash for unknown users to equalise timing) then `issue_token()`. Failure →
  `UnauthorizedError` → 401. Public.

### `documents.py` — upload / list / delete (`/documents`)
- **Use:** `POST /documents` (202 + background indexing), `GET /documents`
  (list summaries), `DELETE /documents/{id}` (204 / 404).
- **Why it's here:** ingestion is the entry to the whole system — the RAG
  pipeline needs documents to answer anything.
- **If missing:** nothing can be indexed, listed, or removed; the frontend
  Upload/Documents pages are dead.
- **What it contributes:** the data-in side of the loop. Upload validates
  extension + size synchronously (bounded-chunk read fails fast on oversized
  files) and hands indexing to `BackgroundTasks` so the request returns
  immediately; listing/delete read the vector store as the source of truth.
- **How it works:** `IndexingService.prepare_upload()` persists the file to
  `data/uploads`, `background_tasks.add_task(indexer.index_receipt, …)`
  schedules ingestion. List/delete go through `indexer.list_documents()`
  (distinct ids from the vector store) and `indexer.delete_document()`.
  Protected.

### `search.py` — retrieval (`POST /search`)
- **Use:** runs the configured retrieval strategy (semantic/BM25/hybrid/rerank)
  and returns ranked chunks.
- **Why it's here:** exposes retrieval independently of chat — the frontend
  Search page and any consumer that wants raw chunks.
- **If missing:** retrieval is only reachable inside chat; no way to inspect
  what the index would return for a query.
- **What it contributes:** a debuggable, guardable window into the retrieval
  pipeline.
- **How it works:** `Guardrails.check_input(query)` first (a blocked query →
  `GuardrailError` → 400), then `Retriever.search(query, top_k, collection,
  where)` where `where` becomes a `MetadataFilter`. Protected.

### `chat.py` — grounded Q&A (`POST /chat`, `POST /chat/stream`)
- **Use:** one-shot JSON answers and SSE-streamed answers with citations and
  persisted sessions.
- **Why it's here:** the flagship feature — the actual RAG conversation.
- **If missing:** the entire point of the product is gone; the frontend Chat
  page has nothing to call.
- **What it contributes:** the end-to-end loop (history → guard → retrieve →
  rerank → pack prompt → LLM → output guard → cite → persist) exposed as a
  clean API.
- **How it works:** both handlers call `ChatService.answer()` /
  `answer_stream()`. The stream endpoint wraps the async generator in a
  `StreamingResponse(media_type="text/event-stream")` and yields one
  `data: {json}\n\n` frame per event (`session`, `delta`…, `done`). Protected.
