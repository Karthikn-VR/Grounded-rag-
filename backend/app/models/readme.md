# models — domain and API models

The data shapes that travel through the system. Two flavours, used
deliberately:

- **Pydantic `BaseModel`** — API contracts (request/response bodies), because
  FastAPI validates/serialises them automatically.
- **`@dataclass`** — internal records (documents, chunks), because they are
  plain in-process objects with no validation need.

## Files

### `document.py` — document domain models
- **Use:** `Heading`, `DocumentPage`, `DocumentMetadata`, `DocumentSummary`,
  `Document`, plus `_utc_now`.
- **Why it's here:** ingestion produces structured documents; these are the
  shapes the pipeline and the documents API expose.
- **If missing:** ingestion has no result type; the upload/list/delete routes
  have nothing to return.
- **What it contributes:** the typed view of a document — pages, headings,
  metadata, and the API-facing summary (id, source name, chunk/page counts).
- **How it works:** dataclasses; `DocumentSummary` is the Pydantic-free record
  the documents router serialises.

### `chunk.py` — `Chunk`
- **Use:** the **unit of retrieval** — one retrievable text span with
  `document_id`, `page`, `section`, and chunk ordering metadata.
- **Why it's here:** the entire retrieval/citation stack is defined in terms of
  chunks; page + section metadata must survive into the vector store so later
  phases can filter and cite.
- **If missing:** there is no retrieval unit — chunking, indexing, retrieval,
  and citations all collapse.
- **What it contributes:** the shared currency of the whole RAG loop.
- **How it works:** dataclass with `chunk_id` (stable, hashable), `page`
  (int | None), `section` (heading path), and text.

### `chat.py` — chat models
- **Use:** `ChatRole` (`system`/`user`/`assistant`) and `ChatMessage`, with
  `.to_wire()` producing the OpenAI-compatible message dict.
- **Why it's here:** the LLM service and prompt builder both speak chat
  messages; one type keeps the wire format consistent.
- **If missing:** there is no message abstraction — LLM payload construction
  becomes ad hoc.
- **What it contributes:** the message contract between prompt builder, memory,
  LLM service, and the wire.
- **How it works:** `ChatRole` is a `StrEnum`; `ChatMessage.to_wire()` returns
  `{"role": ..., "content": ...}`.

### `response.py` — `Citation` + `RAGResponse`
- **Use:** the structured chat answer: `answer`, `citations`, `used_chunks`,
  `total_chunks`, `latency_ms`, `model`.
- **Why it's here:** chat output must be machine-parseable — the UI renders
  citations, and evaluation reads `used_chunks`/`total_chunks`.
- **If missing:** `/chat` has no response type; citations and grounding
  metadata are lost.
- **What it contributes:** the product's core output contract.
- **How it works:** Pydantic models; `Citation` carries `index`, `document_id`,
  `source_name`, `page`, `section`, `snippet`.

### `auth.py` — `TokenResponse`
- **Use:** the login response body: `access_token`, `token_type`, `expires_in`,
  `username`.
- **Why it's here:** defines the auth API contract the frontend consumes.
- **If missing:** `/auth/token` has no response model.
- **What it contributes:** a stable, documented token response.
- **How it works:** Pydantic model returned by `auth.issue_token`.
