# Interview.md — possible questions & strong answers

*Every question an interviewer could plausibly ask about this project, with
answers that reference the actual implementation. Organised by topic. Use this
as a rehearsal script: each answer has a 2–3 sentence core you should be able to
say cold, with supporting detail you can go deeper on if asked.*

---

## A. Architecture & design

**A1. Walk me through the architecture of this RAG system.**
> It's a layered FastAPI application split into two loops. The **indexing loop**:
> upload → format loader (PDF/DOCX/MD/TXT, hand-rolled) → cleaner → parser
> (pages + headings) → chunker (page- and heading-aware) → embed
> (`BAAI/bge-small-en-v1.5`, batched) → ChromaDB. The **query loop**: input
> guardrail → retrieve (semantic + BM25 fused by RRF, optionally re-ranked by a
> cross-encoder) → budget-aware prompt builder → LLM → output guardrail →
> citation extraction → persist both turns. Every layer is DI-wired through one
> composition root (`app/api/dependencies.py`), services follow a single shape
> `Service(settings, logger, *, injectable_factory=None)`, and heavy models are
> lazy-loaded so tests and CI run without them.

**A2. Why did you hand-roll everything instead of using LangChain?**
> Three reasons. Transparency — a LangChain chain is a black box of undocumented
> magic; my pipeline is readable line by line, which is what a reviewer wants.
> Control — I choose the exact BM25 formula, chunk boundaries, and RRF constant
> rather than whatever the library defaults to. And portfolio value — the code
> itself is the deliverable; wrapping someone else's library demonstrates
> nothing. LangChain also churns its API; mine can't break.

**A3. What does "Clean Architecture-lite" mean in this codebase?**
> Packages depend inward: `api` → `chat`/`auth` → `core`/`retrieval`/
> `ingestion` → `models`. Route handlers contain zero business logic — they
> parse, validate, delegate, and serialise. The composition lives in one place
> (`api/dependencies.py`), so the pipeline appears once, not in every handler.

**A4. How is dependency injection implemented?**
> Every service is constructed as `Service(settings, logger, *, injectable_factory=None)`,
> and `app/api/dependencies.py` is the composition root: one cached provider per
> service (vector store, embedder, retriever, guardrails, LLM, database, chat
> service, auth service, current-user dependency). Tests override a single
> provider via FastAPI's `app.dependency_overrides` and the whole stack swaps to
> fakes. No module globals, no service locator — that's what makes the suite run
> without torch.

**A5. Why lazy-load heavy models instead of importing at module level?**
> An eager import means every process pays 2+ GB and tens of seconds at startup —
> even for a health check. Lazy loading keeps boot fast, keeps heavy packages
> (sentence-transformers, tiktoken, ragas) out of CI, and lets tests inject a
> deterministic fake. The factory is the seam: `model_factory=None` default does
> the real lazy import; tests pass a stub.

**A6. How do you keep the app testable without real models?**
> Through the injectable factories everywhere — a fake embedder that returns
> one-hot vectors, a fake httpx client for the LLM, a fake tokenizer, a fake
> cross-encoder, a fake ragas runner. Each tests the *logic* of the service
> (batching, ordering, retries, error wrapping) without ever loading a model or
> touching the network. That's why CI uses a light `requirements-dev.txt`.

---

## B. Ingestion & chunking

**B1. How does ingestion work end to end?**
> `POST /documents` validates extension + size synchronously (bounded 1 MB
> reads so an oversized file fails before it's buffered), persists to
> `data/uploads`, and schedules `index_receipt` on FastAPI `BackgroundTasks`
> so the request returns 202 immediately. The background task runs
> loader → cleaner → parser → metadata → chunker, embeds each chunk, and adds
> to ChromaDB. Listing reads distinct document ids from the vector store;
> deleting removes chunks by `where` filter plus the upload file.

**B2. Why one loader per format instead of a universal extractor?**
> Formats are structurally different — PDF is page-based, DOCX is XML
> paragraphs with styles, Markdown has heading syntax, TXT is plain. A
> universal extractor is a compromise that does none of them well. Each loader
> targets its format with the minimal tool (`pypdf`, `python-docx`, stdlib) and
> produces a **common** `LoaderResult` (text + headings + page breaks), so the
> rest of the pipeline stays format-agnostic. The extension→loader map is the
> single source of truth for what can be ingested.

**B3. Why carry page and section metadata on every chunk?**
> Chunks are the unit of retrieval, and attribution is the point of RAG. Page +
> section survive into vector-store metadata so I can filter by them, generate
> citations (`name, p.3, §Installation`), and show sources in the UI. Without
> them, answers are unverifiable.

**B4. How does the chunker decide boundaries?**
> It walks sections in document order (headings attach to their body), respects
> page boundaries, merges up to `chunk_size` tokens while keeping headings
> attached, and recursively splits oversized segments at sentence/word
> boundaries with a configurable overlap. This is heading- and page-aware rather
> than fixed-size, so a section stays a retrievable unit.

**B5. What happens if a single paragraph is longer than the chunk size?**
> The recursive splitter breaks it at sentence/word boundaries. In the prompt
> builder, an oversized chunk is **skipped, not fatal** — smaller chunks behind
> it still fit the budget. Both are covered by tests.

---

## C. Embeddings & vector store

**C1. Why `BAAI/bge-small-en-v1.5` (384-dim)?**
> Strong MTEB retrieval scores for its size, fast and small to host, and a
> recognised name. It's configurable in `.env`, so "what if you needed a better
> model" is a one-line change — the honest answer to that follow-up.

**C2. How do you batch embeddings and why cache them?**
> `embed_many` calls `model.encode(batch_size=…)` for throughput, and a bounded
> LRU cache dedupes repeated texts so identical queries/docs don't re-embed.
> There's also a dimension-mismatch guard: if a model's output width ever
> disagrees with the collection, it warns loudly instead of silently corrupting
> the index.

**C3. Why ChromaDB rather than FAISS/Qdrant/Pinecone?**
> Chroma is a Python-native library with local persistence — no separate server
> and no vendor for the default deployment. FAISS lacks persistence and a
> metadata story out of the box; Qdrant/Pinecone add operational weight. The
> store is behind a `VectorStore` ABC, so swapping to Qdrant later is writing
> one class.

**C4. What testing gotchas did ChromaDB surface?**
> Two big ones. Chroma's `System` is a **process-level singleton** — every
> `EphemeralClient()` shares one in-memory store, so tests pollute each other;
> I isolate with `EphemeralClient(settings=Settings(allow_reset=True))` then
> `client.reset()` per test. And Chroma rejects empty metadata dicts and raises
> `InvalidArgumentError` (not `InvalidDimensionException`) on dimension
> mismatch — so I sanitise metadata and validate dimensions before Chroma sees
> them, translating its errors into my domain hierarchy.

---

## D. Retrieval, hybrid & rerank

**D1. Compare semantic vs BM25 retrieval.**
> Semantic search embeds query and chunks and does cosine similarity — it
> handles paraphrase, synonym, and intent, but it misses exact terms, acronyms,
> and IDs (an identifier like "RMSE-0092" embeds nowhere near its paraphrase).
> BM25 is exact-term lexical scoring — it catches those identifiers but misses
> paraphrase. They have complementary failure modes; that's exactly why they're
> fused.

**D2. How is BM25 implemented?**
> Hand-rolled Okapi BM25 over a `[a-z0-9]+` tokenizer with a small stopword set:
> `score = Σ idf(qi)·f(qi,D)·(k1+1) / (f(qi,D) + k1·(1−b+b·|D|/avgdl))`, `k1=1.5`,
> `b=0.75` from settings. The index is **rebuilt per query** — O(n), fine at
> this scale, and always fresh (a correctness win). Scores are normalised to the
> similarity shape so fusion treats both backends uniformly.

**D3. Why hybrid retrieval, and why RRF instead of weighted score averaging?**
> Hybrid because each backend fails where the other succeeds. RRF because the
> two backends emit scores on **incomparable scales** (cosine in [-1,1], BM25
> in (0,∞)) — averaging would need fragile calibration. RRF discards raw scores
> and fuses on **rank only**: `score(d) = Σ 1/(k + rank(d))` with `k=60`. No
> calibration, deterministic. Each backend fetches `hybrid_candidates` (20)
> before fusing, then trims to `top_k`.

**D4. How does reranking work and why is it a separate stage?**
> A bi-encoder encodes query and chunk independently — fast but coarse. A
> cross-encoder attends to (query, chunk) *together*, which is far more
> accurate but too slow for the whole corpus. So it's a two-stage pattern:
> **cheap hybrid recall → expensive cross-encoder precision on the top
> candidates**. `RerankRetriever` = hybrid(candidates) → rerank in one batched
> predict → trim to `top_k`. It's registered as just another `retrieval_mode`,
> so it slots in with zero pipeline changes.

**D5. How do you avoid the cross-encoder's cost?**
> The batch size is configurable (`reranker_batch_size`), it runs on the
> `hybrid_candidates` (20) not the corpus, and the model is lazy-loaded with an
> injectable factory mirroring `EmbeddingService`. In tests it's a fake, so the
> real weights never load in CI.

---

## E. Prompts, tokenizer & LLM

**E1. How does the prompt builder manage the context budget?**
> It packs ranked chunks best-first into `max_context_tokens` (4096 by default)
> using the tokenizer. It records `packed_chunks` — exactly which chunks made
> it in — which is what citations map against. It **skips** an oversized chunk
> rather than stopping, so smaller chunks behind it still fit. If the query or
> scaffolding alone exceeds the budget it raises `ValidationError`.

**E2. Why tiktoken for token counting?**
> Context windows are token-based, not character-based. tiktoken's `cl100k_base`
> is the same BPE family OpenAI models use, so counts closely match the model's
> own view — far better than `len(text.split())`. It's lazy-loaded and
> injectable, so tests use a fake and CI never needs it.

**E3. How does the LLM service handle failures?**
> It retries transport errors and 429/500/502/503/504 with exponential backoff
> (`llm_max_retries`), and wraps any terminal failure in `ExternalServiceError`.
> The API key lives only in the Authorization header and is never logged or
> included in error messages. Streaming is handled by parsing SSE `data:` frames
> from the response body. The httpx client is injectable so tests use a fake and
> never touch the network.

**E4. Why an OpenAI-compatible endpoint instead of a specific vendor SDK?**
> It's the de-facto standard protocol, and OmniRouter exposes it. Using httpx
> against that protocol avoids pinning to a vendor SDK and keeps the model a
> configuration value (`LLM_MODEL`), not code.

**E5. Why does the RAG response include `used_chunks` vs `total_chunks`?**
> It tells the consumer how much of the retrieved context actually fit the
> budget — a transparency signal for grounding. If `used < total`, the answer
> was built from less context than retrieval found, which matters when
> debugging quality.

---

## F. Guardrails & security

**F1. How do guardrails work, and why input *and* output?**
> Input guardrails run before the LLM (and before the index in `/search`) to
> block prompt injection, jailbreaks, and disallowed instructions before any
> cost or exfiltration. Output guardrails run on the generated answer to block
> refusals, PII (email/phone/SSN), forbidden topics, and length abuse. Both are
> table-driven regex policies with injectable patterns, returning
> `GuardrailVerdict(allowed, reasons)`. A blocked verdict becomes
> `GuardrailError` → 400.

**F2. Why regex instead of an LLM-based filter?**
> Guardrails run on every request on the hot path — regex is deterministic,
> instant, and unit-testable (30 tests). An LLM judge is slow, flaky, and costs
> tokens. The honest limit is that regex misses clever paraphrase, which is why
> it's defence-in-depth (input + output) and the policy is a config a
> model-based judge could later complement.

**F3. How is the JWT implemented without external libraries?**
> HS256 in stdlib: base64url JSON header+payload, HMAC-SHA256 signature with
> `secret_key`, `exp` claim checked on decode, injectable `now` for expiry
> tests. `TokenError` hierarchy distinguishes invalid vs expired. Passwords use
> PBKDF2-HMAC-SHA256 with a per-password random salt and iterations embedded in
> the stored hash (`pbkdf2_sha256$iter$salt_hex$digest_hex`), verified with
> constant-time `hmac.compare_digest`.

**F4. How do you prevent login timing attacks?**
> Two things. `verify_password` uses `hmac.compare_digest` (constant-time). And
> `AuthService.__init__` computes a **dummy PBKDF2 hash once**, then reuses it
> for unknown usernames — so "user doesn't exist" takes the same wall-clock
> time as "wrong password", closing the user-enumeration timing channel.

**F5. What does the auth model protect?**
> `create_app` mounts health and auth/token publicly; every other router
> (documents, search, chat) is behind `dependencies=[Depends(get_current_user)]`
> which parses `Authorization: Bearer <token>`. The frontend mirrors this with a
> `ProtectedRoute` and bounces to login on any 401.

---

## G. Chat, memory & database

**G1. How does multi-turn memory work?**
> `ChatService` resolves or creates a session, loads the recent
> `chat_history_turns` (default 10) from SQLite, includes them in the prompt so
> context is carried, and persists both the user and assistant turns after
> answering. Sessions can be created, listed, deleted; messages are stored
> chronologically.

**G2. Why stdlib `sqlite3` and not SQLAlchemy?**
> The relational surface is two tables (sessions, messages). SQLAlchemy + Alembic
> would be a heavy dependency for shapes ~100 lines of parameterised SQL cover.
> The subtle part is done right: SQLite `:memory:` is **per-connection**, so
> `Database` holds one persistent connection (`check_same_thread=False`, WAL,
> busy_timeout) and every operation wraps a transaction with `with conn:`.

**G3. What lives in SQLite vs the vector store?**
> SQLite stores chat sessions and messages only. Document chunks live in
> ChromaDB, which is the source of truth for what's searchable. Keeping them
> separate means the chat layer never competes with the index, and document
> lifecycle (list/delete) is driven by the vector store.

**G4. How does streaming chat work over HTTP?**
> `POST /chat/stream` returns a `StreamingResponse` with
> `media_type="text/event-stream"`, yielding one `data: {json}\n\n` frame per
> event: a `session` frame, then `delta` frames as tokens arrive, then a `done`
> frame with citations and stats. On the client, a **fetch-based SSE reader**
> (not `EventSource`) is required because the endpoint is a POST — EventSource
> only does GET.

---

## H. API & DI

**H1. How are routes protected and how is DI wired?**
> `main.py` mounts routers under `settings.api_v1_prefix`. Health and auth/token
> are public; documents/search/chat are protected by a router-level
> `dependencies=[Depends(get_current_user)]`. Services come from cached
> providers in `api/dependencies.py`, all overridable per test.

**H2. How does the error envelope work?**
> Any `AppError` subclass carries a stable snake_case `code`; global handlers in
> `core/exceptions.py` serialise every failure — domain errors, HTTP exceptions,
> Pydantic validation errors, and an unhandled-500 catch-all — into
> `{"error": {"code", "detail"}}` with the right status. The frontend
> normalises on exactly this shape, so "show the backend's message" is one
> interceptor.

**H3. Why does upload return 202 instead of doing the work inline?**
> Indexing involves parsing + embedding, which can take seconds to minutes. If
> the request blocked on it, the client would hang and the request would tie up
> a worker. Returning 202 with a status of `"indexing"` lets the UI give
> immediate feedback; FastAPI's `BackgroundTasks` runs the rest after the
> response. (In production you'd swap in a queue.)

---

## I. Frontend

**I1. Why SSE and not WebSockets for chat?**
> The use case is one-directional: the server streams tokens to the client. SSE
> is HTTP-based, works through proxies (with `proxy_buffering off`), and is
> simpler than WebSocket state management. We don't need client→server realtime.

**I2. Why a fetch-based SSE reader instead of `EventSource`?**
> `EventSource` only supports GET, and our chat stream is a POST (it sends a
> query body). So `streamSse` reads `response.body` with a
> `ReadableStreamDefaultReader`, buffers decoded text, splits on `\n\n` frame
> boundaries, and parses each `data:` line as JSON, skipping malformed frames
> without killing the stream.

**I3. How does the client handle auth?**
> `AuthContext` keeps `{token, username}` seeded from `localStorage`. An axios
> request interceptor attaches `Authorization: Bearer <token>` to every call; a
> response interceptor normalises the error envelope and, on 401, clears the
> token and bounces to `/login`. `ProtectedRoute` gates routes client-side as a
> belt-and-suspenders alongside the API's 401s.

---

## J. Evaluation

**J1. What metrics do you compute, and what does each mean?**
> Four RAGAS-style metrics. `context_precision` — how much of the retrieved
> context is relevant, weighted toward the top of the ranking. `context_recall`
> — what fraction of the known-relevant chunks were found. `faithfulness` — the
> fraction of the answer's claims supported by the context it was grounded in.
> `answer_relevancy` — how similar the answer is to a reference answer (token
> Jaccard by default).

**J2. Why deterministic metrics instead of an LLM judge?**
> So evaluation runs in CI and means the same thing every run — no network, no
> flakiness, no cost. `faithfulness` and `answer_relevancy` accept injectable
> scorers, so a deployment can swap in an LLM/embedding judge later without
> changing call sites. The "bring your own judge" path is a config, not a
> rewrite.

**J3. How is RAGAS integrated, and why is it optional?**
> `RagasEvaluator` lazy-imports ragas through an injectable runner factory —
> tests substitute a fake, CI never needs it, and if ragas isn't installed it
> raises `ExternalServiceError("ragas is not installed")`. Ragas is allowed for
> metrics only, never in the retrieval pipeline.

**J4. How do you prove a benchmark run is reproducible?**
> `BenchmarkRunner.run()` computes the four metrics per sample over a labelled
> dataset, and `save_report` writes timestamped `.json` + `.md` including a
> config snapshot (retrieval mode, top-k, model, context budget) — so every
> report says exactly what pipeline produced it.

---

## K. Testing

**K1. How many tests, and how are they organised?**
> 297 tests across 18 files in `backend/tests/`, one file per feature area
> (ingestion, chunking, embeddings, vector store, retrieval, BM25, hybrid,
> reranker, prompts, LLM, guardrails, citations, chat, API, auth,
> evaluation). Each phase added its tests with at least one integration test
> exercising the real pipeline with fakes substituted only at the model seams.

**K2. How do you test without real models?**
> Injectable factories everywhere: fake embedder (one-hot vectors), fake httpx
> client, fake tokenizer, fake cross-encoder, fake ragas runner. Tests assert
> the *logic* (ordering, batching, retries, error wrapping, budget packing)
> rather than model quality. CI installs only the light `requirements-dev.txt`.

**K3. What's the most interesting testing problem you hit?**
> The ChromaDB process-level singleton — every `EphemeralClient` shares one
> in-memory store, so tests silently polluted each other. The fix (per-test
> `client.reset()` with `allow_reset=True`) forced me to understand how Chroma
> manages state, which is exactly the kind of thing worth telling an
> interviewer about. Also: structlog's stdout handle is fixed at configure
> time, so `capsys` can't capture service logs — I inject a logger stub into
> services under test.

---

## L. Deployment, CI/CD, ops

**L1. Why does CI install a subset of requirements instead of the full file?**
> The full `requirements.txt` pulls in torch + model weights (~2 GB). The tests
> never touch those — fakes stand in at the model seams — so CI installs the
> light `requirements-dev.txt`, runs ruff + the 297-test suite + a boot check,
> and finishes quickly. The heavy image is built only for actual deployment.

**L2. Why an nginx reverse proxy in production, and why `proxy_buffering off`?**
> The frontend container is static files served by nginx; nginx also proxies
> `/api/` → `backend:8000`, mirroring the Vite dev proxy so the same relative
> `/api/v1` bundle works in both environments. `proxy_buffering off` is
> essential for SSE — a buffered proxy collects the whole stream and the chat
> UI would hang until the end.

**L3. What does the deploy pipeline do?**
> It's manual (`workflow_dispatch`) and conservative: `docker compose config -q`
> validates the compose file, `docker compose build backend` builds the heavy
> image, and a clearly-marked placeholder is where real CD (compose push /
> ssh / terraform) would slot in. No auto-deploys — deployment stays a human
> decision.

---

## M. Trade-offs & judgement

**M1. What are the biggest limitations of this system?**
> Honest list: BM25 rebuilds per query (O(n) — fine now, needs an incremental
> index at scale); regex guardrails can be evaded by paraphrase; tiktoken
> approximates a custom LLM's tokenizer; ChromaDB local is single-node; there's
> a single seeded admin account; deploy is manual. Each has a documented escape
> hatch (swap `VectorStore`, model-based guardrail, refresh tokens, real CD).

**M2. How would you scale this to thousands of documents and many users?**
> First, the `VectorStore` ABC already isolates storage — swap in a distributed
> Qdrant/weaviate. Make the BM25 index incremental or move it to a real search
> engine. Move `BackgroundTasks` indexing to a queue (Redis/Celery). Move chat
> state to Postgres. Add multi-user with roles, rate limiting, and refresh
> tokens. The architecture was designed so each of those is contained.

**M3. What would you do next, given more time?**
> A model-based guardrail judge to complement the regex layer; a bigger
> labelled eval dataset and RRF `k` tuning; streaming token back-pressure and
> cancellation; and finishing the CD pipeline (push + terraform). In an
> interview I'd also mention prompt-eval iteration — measuring faithfulness
> against a real dataset before tuning anything.

**M4. Why did you choose to make every strategy a configuration value?**
> `RETRIEVAL_MODE=semantic|bm25|hybrid|rerank` means the trade-off between cost
> and quality is an ops decision, not a code change — you can run `hybrid` in
> dev and `rerank` in prod, or A/B them. It also made the whole retrieval layer
> a demonstration of the strategy pattern, which is exactly what I wanted to
> show.

---

## N. Rapid-fire "why not X"

- **Why not LangChain?** Black box, churny API, and the code itself is the deliverable.
- **Why not Qdrant/Pinecone?** A server/vendor where a library suffices at this scale; the ABC keeps them swappable.
- **Why not FAISS?** No persistence or metadata story out of the box.
- **Why not SQLAlchemy?** Two tables don't justify an ORM.
- **Why not passlib/python-jose?** HS256 JWT and PBKDF2 are ~70 lines of stdlib; fewer deps, fully understood.
- **Why not Bootstrap?** Five screens don't justify a UI framework; the bundle stays small.
- **Why not WebSockets?** One-directional streaming is SSE's job, and it survives proxies.
- **Why not an LLM guardrail filter?** Slow, flaky, and costly on the hot path; regex is deterministic and testable.
- **Why not weighted-score fusion?** The two backends' scores are on incomparable scales; RRF needs none.
