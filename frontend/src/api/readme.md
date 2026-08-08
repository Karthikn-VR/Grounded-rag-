# src/api — the backend client layer

The only modules that talk to the backend. A shared axios `client` with JWT
interceptors and error-envelope normalisation, one small module per resource
(auth, documents, search, chat), and a fetch-based SSE reader for streaming.

## Files

### `client.js` — shared axios instance
- **Use:** creates the axios client with base `/api/v1`, adds the
  `Authorization: Bearer <token>` header to every request, and normalises
  backend `{error: {code, detail}}` envelopes into `error.message` / `error.code`.
- **Why it's here:** every endpoint shares auth + error handling; one place
  beats duplication.
- **If missing:** no request carries a token and no error envelope is parsed —
  every page breaks, and 401s never redirect to login.
- **What it contributes:** the JWT interceptor and the single source of
  error-message truth for the UI.
- **How it works:** axios interceptors. A **401** clears the stored token and
  bounces to `/login`; otherwise the envelope's `detail`/`code` replace the raw
  axios error so the UI shows the backend's message.

### `sse.js` — `streamSse(response)` SSE reader
- **Use:** parses a `fetch`-based SSE response and yields one parsed JSON event
  per `data:` frame.
- **Why it's here:** the chat stream endpoint is a **POST**, so the browser's
  `EventSource` (GET-only) can't be used — the response body must be read
  manually.
- **If missing:** streaming chat cannot be consumed at all.
- **What it contributes:** the streaming primitive the Chat page relies on.
- **How it works:** reads `response.body` via `ReadableStreamDefaultReader`,
  buffers decoded text, splits on `\n\n` frame boundaries, parses each `data: `
  line as JSON (skipping malformed frames without killing the stream).

### `auth.js` — `login(username, password)`
- **Use:** `POST /auth/token`; returns the token response.
- **Why it's here:** the only auth endpoint; one small wrapper.
- **If missing:** login is impossible — every protected page is unreachable.
- **What it contributes:** the login API call.
- **How it works:** `client.post("/auth/token", {username, password})`.

### `documents.js` — upload/list/delete
- **Use:** `uploadDocument(file, onUploadProgress)`, `listDocuments()`,
  `deleteDocument(documentId)`.
- **Why it's here:** powers the Upload and Documents pages.
- **If missing:** no way to add, see, or remove documents — the RAG index is
  frozen.
- **What it contributes:** the document lifecycle API.
- **How it works:** `FormData` multipart POST with an upload-progress callback
  (axios `onUploadProgress`); GET list; DELETE by id.

### `search.js` — `search(query, {top_k, where})`
- **Use:** `POST /search` returning ranked chunks.
- **Why it's here:** powers the Search page (and any raw retrieval view).
- **If missing:** retrieval is only reachable through chat.
- **What it contributes:** the retrieval API call.
- **How it works:** POSTs the query + options; the response's `results` render
  directly.

### `chat.js` — `chat()` + `chatStream()`
- **Use:** `POST /chat` for one JSON answer; `chatStream()` for the SSE stream
  (yields parsed `session`/`delta`/`done` events).
- **Why it's here:** the flagship feature's API.
- **If missing:** the Chat page has nothing to call.
- **What it contributes:** both the plain and streaming chat paths.
- **How it works:** `chat` posts to `/chat`; `chatStream` uses `fetch` (to avoid
  axios interceptors mangling the stream body) with `streamSse`, forwarding the
  `done` frame's citations + latency.
