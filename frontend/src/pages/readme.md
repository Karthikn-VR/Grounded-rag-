# src/pages — route pages

One page per app screen. Pages compose the shared components and call the `api/`
modules; they hold page-local UI state and render the result. No axios, no
tokens, no routing logic live here — that's all below them.

## Files

### `Login.jsx` — Login
- **Use:** username/password form; on success stores the token (via
  `useAuth().login`) and navigates to `/chat`.
- **Why it's here:** the entry gate for the whole app.
- **If missing:** no way to authenticate — every protected page bounces to a
  dead login route.
- **What it contributes:** the auth UI + error display for bad credentials.
- **How it works:** local form state → `login()` → `navigate("/chat")`; backend
  `401` shows "Invalid username or password".

### `Chat.jsx` — Chat
- **Use:** the streaming chat interface: message list, input, streaming deltas
  rendered live, citations from the `done` event, and latency/model metadata.
- **Why it's here:** the flagship screen.
- **If missing:** the product's headline feature has no UI.
- **What it contributes:** the end-to-end conversation UX — streams the answer
  token-by-token via `chatStream()`, accumulates deltas, then renders citations
  + `latency_ms`/`model` from the final event.
- **How it works:** manages a message array + streaming buffer; while the
  generator yields `delta` events it appends to the in-flight message; on
  `done` it finalises the message with its citations.

### `Search.jsx` — Search
- **Use:** query → ranked chunk results (text, score, source page/section).
- **Why it's here:** exposes raw retrieval for inspection and debugging without
  a full chat turn.
- **If missing:** retrieval is only visible through the lens of a generated
  answer.
- **What it contributes:** a debuggable window into what the index actually
  returns.
- **How it works:** calls `search()`, renders each result with its score and
  metadata.

### `Upload.jsx` — Upload
- **Use:** file picker + progress bar + status; uploads via
  `uploadDocument(file, onUploadProgress)`.
- **Why it's here:** the data-in side of the product.
- **If missing:** no way to add documents — the index stays empty forever.
- **What it contributes:** the ingestion UI with real progress feedback.
- **How it works:** a hidden `<input type="file">` + custom drop zone; the
  axios progress callback drives the bar; on 202 it reports the background
  indexing status.

### `Documents.jsx` — Documents
- **Use:** table of indexed documents (source, chunk/page counts) with a
  delete action.
- **Why it's here:** document lifecycle management.
- **If missing:** no way to see or remove what's indexed.
- **What it contributes:** the document inventory + deletion.
- **How it works:** `listDocuments()` on mount; per-row delete calls
  `deleteDocument()` then refreshes.
