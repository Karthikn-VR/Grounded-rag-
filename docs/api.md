# API

Base path: `/api/v1` (configurable via `API_V1_PREFIX`).

Interactive docs are served at `/api/v1/docs` in non-production environments.

## Authentication

`POST /auth/token` exchanges credentials for a JWT bearer token.

```json
{"username": "admin", "password": "…"}
```

```json
{"access_token": "eyJ…", "token_type": "bearer", "expires_in": 3600, "username": "admin"}
```

Send `Authorization: Bearer <token>` on every protected route. Expired or
missing tokens return `401 {"error": {"code": "unauthorized", …}}`. Everything
except `/health` is protected.

## Endpoints

### `GET /health` — liveness probe (public)

```json
{"status": "ok", "service": "Production RAG", "version": "0.1.0", "environment": "development", "timestamp": "…"}
```

### `POST /documents` — upload for background indexing (202)

`multipart/form-data` with a `file` field. Validates extension (PDF/MD/TXT/DOCX)
and size (≤ 25 MB) synchronously; indexing runs in the background.

```json
{"document_id": "…", "filename": "guide.md", "size_bytes": 1234, "status": "indexing"}
```

### `GET /documents` — list indexed documents

```json
[{"document_id": "…", "source_name": "guide.md", "chunk_count": 12, "page_count": 3}]
```

### `DELETE /documents/{document_id}` — delete a document and its chunks

### `POST /search` — retrieve chunks

```json
{"query": "how do I configure X?", "top_k": 5, "collection": null, "where": {"document_id": "…"}}
```

```json
{"query": "…", "results": [{"id": "…", "score": 0.91, "text": "…", "metadata": {"page": 2, "section": "Config", "source_name": "guide.md", "document_id": "…"}}]}
```

### `POST /chat` — one grounded answer

```json
{"query": "…", "session_id": null, "top_k": 5, "collection": null, "where": null, "model": null}
```

```json
{"session_id": "…", "response": {"answer": "…", "citations": [{"index": 1, "document_id": "…", "source_name": "guide.md", "page": 2, "section": "Config", "snippet": "…"}], "used_chunks": 4, "total_chunks": 5, "latency_ms": 812, "model": "qwen3-coder"}}
```

Pass a `session_id` to continue a conversation.

### `POST /chat/stream` — SSE streaming answer

Returns `text/event-stream`. See [Architecture → Request lifecycle](architecture.md#request-lifecycle-chatstream)
for the event shape.

## Error envelope

Every failure returns `{"error": {"code": "<snake_case>", "detail": "…"}}` with
an appropriate HTTP status. Common codes: `unauthorized`, `not_found`,
`validation_error`, `conflict`, `ingestion_error`, `guardrail_violation`,
`external_service_error`, `file_size_exceeded`, `unsupported_extension`.

## Frontend

The SPA (`frontend/`) calls these endpoints through a relative `/api/v1` base.
In development the Vite proxy forwards `/api` → `http://localhost:8000`; in
Docker the nginx container proxies `/api/` → `backend:8000`.
