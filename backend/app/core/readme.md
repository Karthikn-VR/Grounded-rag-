# core — infrastructure services

The foundational, dependency-free-by-design layer: domain exceptions, error
serialisation, embeddings, LLM client, prompt assembly, tokenizer, and
stateless security primitives. Everything else depends on `core`; `core`
depends on nothing in the project.

This is also where the **lazy-loading rule** lives: heavy/model dependencies
(torch + sentence-transformers, tiktoken) are imported *inside* factory
functions so the app and tests run without them, and are injectable for fakes.

## Files

### `__init__.py` — package surface
- **Use:** re-exports `EmbeddingModel`, `EmbeddingService`.
- **Why it's here:** lets consumers depend on `app.core` rather than the deep
  module path.
- **If missing:** those imports break.
- **What it contributes:** a stable import surface for the most-used class.

### `exceptions.py` — domain exception hierarchy + handlers
- **Use:** `AppError` and subclasses — `NotFoundError`, `ConflictError`,
  `UnauthorizedError`, `ForbiddenError`, `ValidationError`, `GuardrailError`,
  `ExternalServiceError`, `ServiceUnavailableError`, `IngestionError`,
  `UnsupportedFormatError`, `FileSizeError` — plus `register_exception_handlers`
  that serialises them into `{"error": {"code", "detail"}}`.
- **Why it's here:** the contract is "raise typed domain errors, never return
  error payloads". A central hierarchy gives every layer one way to signal
  failure and one place to render it.
- **If missing:** routes would `try/except` and return ad-hoc error bodies;
  the frontend's error-envelope normalisation and every error test would break.
- **What it contributes:** the uniform error language of the whole API —
  stable codes (`unauthorized`, `not_found`, `validation_error`, …) that the
  frontend and ops tooling depend on.
- **How it works:** each exception carries a stable `code`; FastAPI handlers
  (`AppError`, `HTTPException`, Pydantic `RequestValidationError`, and an
  unhandled-500 catch-all) convert them to JSON responses with the right status.

### `embeddings.py` — `EmbeddingService` (+ `EmbeddingModel` factory)
- **Use:** embeds text (`embed_one` / `embed_many`) with
  `BAAI/bge-small-en-v1.5` (384-dim), batched, with a bounded LRU cache and
  dimension-mismatch warning.
- **Why it's here:** embeddings are the bridge from text to the vector store —
  semantic retrieval cannot exist without this service.
- **If missing:** every semantic/hybrid/rerank path and the ingestion indexer
  fail; the product degrades to keyword-only.
- **What it contributes:** a single, caching, error-aware embedding boundary.
  Model loading is **lazy** (imported inside the factory) and **injectable**, so
  tests use a fake model and CI never installs torch.
- **How it works:** mirrors the DI pattern — `EmbeddingService(settings,
  logger, *, model_factory=None)`; `model_factory()` defaults to a function
  that lazy-imports `sentence_transformers.SentenceTransformer` and loads
  `settings.embedding_model`. Failures become `ExternalServiceError`.

### `llm.py` — `LLMService` (+ `LLMResponse`)
- **Use:** async chat completion against the configured OpenAI-compatible
  (OmniRouter) endpoint, with streaming (`chat_stream`) and non-streaming
  (`chat`), retries, and SSE parsing.
- **Why it's here:** generation is the second half of RAG; the service hides
  transport concerns so `ChatService` stays clean.
- **If missing:** no answers can be generated — chat, streaming, and benchmark
  answer generation all fail.
- **What it contributes:** a resilient, key-safe LLM boundary: transport errors
  and 429/5xx retry with exponential backoff; the API key lives only in the
  Authorization header and never in errors/logs.
- **How it works:** `LLMService(settings, logger, *, client_factory=None,
  sleep=None)` — injectable `httpx.AsyncClient` factory (tests use a fake; no
  network). Builds the OpenAI-compatible payload, honours temperature/timeout/
  retries, parses SSE `data:` deltas for streaming, and wraps failures in
  `ExternalServiceError`.

### `prompts.py` — `PromptBuilder` + `Prompt`
- **Use:** packs ranked chunks best-first into a token budget
  (`max_context_tokens`) and produces the system/user prompt, recording exactly
  which chunks made it in.
- **Why it's here:** context windows are finite; grounding quality depends on
  fitting the *most relevant* chunks while staying under budget.
- **If missing:** chat could overflow the context budget or pack chunks
  arbitrarily, harming quality and breaking the citation mapping.
- **What it contributes:** deterministic prompt assembly and the
  `packed_chunks` list that citations map against. `format_source` renders
  "name, p.N, §Section" for citation labels.
- **How it works:** iterates chunks in relevance order, adds each if it fits
  (skipping oversized chunks so smaller ones behind still fit), raises
  `ValidationError` if the query/scaffolding itself exceeds the budget.
  Deterministic output — unit-tested with a fake tokenizer.

### `tokenizer.py` — `Tokenizer` + `TokenEncoder`
- **Use:** `count_tokens(text)` and `truncate(text, max_tokens)` over a
  lazily-loaded encoder (default: `tiktoken` `cl100k_base`, the same BPE family
  OpenAI models use).
- **Why it's here:** budget packing (Phase 10) needs a cheap, deterministic
  token count; character counts mislead for LLM context windows.
- **If missing:** `PromptBuilder` cannot budget; truncation logic disappears.
- **What it contributes:** a stable token-count abstraction that is exact for
  the OpenAI-compatible family and injectable for tests (tiktoken is lazy).
- **How it works:** `Tokenizer(settings, logger, *, encoder_factory=None)`;
  lazy import of `tiktoken` inside the factory; `ValidationError` on negative
  `max_tokens`; `ExternalServiceError` on encoder load failure.

### `security.py` — stateless security primitives
- **Use:** hand-rolled HS256 JWT (`create_token` / `decode_token`) and
  PBKDF2-HMAC-SHA256 password hashing (`hash_password` / `verify_password`).
- **Why it's here:** the spec chose stdlib-only crypto over heavyweight
  libraries (passlib/jose) — fewer deps, full control, and the algorithms are
  well understood. Stored hash format:
  `pbkdf2_sha256$iterations$salt_hex$digest_hex`.
- **If missing:** login and every protected route break — the API is open.
- **What it contributes:** the crypto core of auth: constant-time comparison
  (`hmac.compare_digest`), per-password random salts, injectable `now` for
  expiry tests, and a clean `TokenError` hierarchy
  (`TokenInvalidError` / `TokenExpiredError`).
- **How it works:** JWT = header.payload.signature over base64url JSON, HMAC
  with `settings.secret_key`; decode verifies signature + `exp`. Passwords use
  PBKDF2 with iterations embedded in the stored value (upgradable over time).
