# Production RAG — How It Works

*The explainer. Read this to understand the whole system: what it does, how a
request flows through it, **why** each engineering choice was made instead of
the more common alternative, and why hybrid approaches appear where they do.
Companion files: `docs/architecture.md` (structure), `docs/api.md`
(contract), `docs/retrieval.md` (retrieval detail), `docs/evaluation.md`
(metrics), `docs/deployment.md` (shipping), and one `readme.md` per folder.*

---

## 1. What this is

A production-grade **Retrieval-Augmented Generation** platform. You upload
documents (PDF, DOCX, Markdown, TXT); the system ingests them into a vector
index; you then ask questions and get **grounded answers** — an answer plus
citations pointing at the exact page/section each claim came from.

The stack:

| Layer | Choice | Why (short) |
| --- | --- | --- |
| API | FastAPI + pydantic | Async-first, typed request/response, OpenAPI for free |
| Pipeline | **Hand-rolled, no LangChain** | Full control, transparency, portfolio-grade code |
| Logging | structlog | Structured, key-value, machine-parseable |
| Config | pydantic-settings + `.env` | Typed, documented, secret-safe |
| Errors | Domain hierarchy → JSON envelope | One error language across the API |
| Embeddings | `BAAI/bge-small-en-v1.5` | Small (384-dim), strong MTEB score, cheap |
| Vector store | ChromaDB (local) | Python-native, lightweight, persistent, no server |
| Retrieval | Semantic + BM25 → **hybrid (RRF)** → cross-encoder rerank | Best-of-both recall + precision |
| Prompt | Budget-aware `PromptBuilder` + tiktoken | Fits the best chunks, never overflows |
| LLM | OpenAI-compatible endpoint (OmniRouter) | Vendor-neutral; one HTTP protocol |
| Chat state | stdlib SQLite (no ORM) | Sessions/messages only; minimal dependency |
| Auth | Hand-rolled HS256 JWT + PBKDF2 (stdlib) | No heavy deps; algorithms are understood |
| Eval | Deterministic RAGAS-style metrics + optional ragas | CI-safe, offline, reproducible |
| Frontend | React + Vite, axios, custom CSS | Functional, deployment-agnostic |
| Deploy | Docker Compose + GitHub Actions | One-command reproducible run |

---

## 2. How a request flows through it

There are two loops. Every feature is one of these.

### Loop A — Indexing (data in)

```
upload → validate (ext/size) → persist file → BackgroundTasks
            → loader (per format) → cleaner → parser → metadata
            → chunker (page + heading aware)
            → embed (batch, cached) → ChromaDB add
```

`POST /documents` returns `202 Accepted` immediately; indexing runs in the
background. The vector store is the **source of truth for what's searchable**:
listing documents reads distinct ids from it, deleting removes chunks by
`where` filter.

### Loop B — Querying (answers out)

```
query → input guardrail → [load history] → retrieve (mode)
     → semantic + BM25 → fuse (RRF) → rerank (optional)
     → PromptBuilder (token-budget pack) → LLM
     → output guardrail → extract citations → persist turns
     → {answer, citations, used_chunks, total_chunks, latency_ms, model}
```

The same pipeline serves `/search` (stops after retrieval) and `/chat` /
`/chat/stream` (full loop). Streaming emits `session` → `delta` × n → `done`
frames over SSE.

---

## 3. The architecture, and why it's shaped this way

### 3.1 Clean-architecture-lite

Packages depend **inward**: `api` → `chat`/`auth` → `core`/`retrieval`/
`ingestion` → `models`. Route handlers contain **zero business logic** — they
parse, validate, delegate to a service, and serialise. 

**Why not the "traditional" approach** (logic in routes, services calling each
other directly)? Because a RAG pipeline is a long chain; if every handler
reassembles it, the chain appears in five places and testing any one link means
running them all. Separating layers makes each link unit-testable and the
composition visible in one place (`api/dependencies.py`).

### 3.2 DI everywhere

Every service is `Service(settings, logger, *, injectable_factory=None)`.
`api/dependencies.py` is the composition root — one cached provider per
service, all overridable in tests via FastAPI's `app.dependency_overrides`.

**Why DI rather than module globals / a service locator?** Globals couple tests
to whatever was set up first and make "swap the embedder for a fake" a global
act. DI means a test swaps **one provider** and the whole downstream stack
changes. This is what makes the 297-test suite run without installing 2 GB of
torch.

### 3.3 Lazy heavy dependencies

Model weights (sentence-transformers, cross-encoder, tiktoken, ragas) are
imported **inside factory functions**, never at module import. The app boots,
tests run, CI runs — all without those packages. They load on first use in
production.

**Why not import eagerly ("traditional")?** An eager import means every process
pays 2+ GB and tens of seconds before serving anything — even for a health
check. Lazy loading keeps the service decoupled and the test story honest.

---

## 4. Why these methods instead of the traditional ones

This is the heart of the explainer — for each stage, the common choice, our
choice, and the reasoning.

### 4.1 No LangChain — hand-rolled pipeline

- **Traditional:** LangChain / LlamaIndex orchestration ("just use
  `load_and_split` + `VectorStoreRetriever`").
- **Ours:** every loader, chunker, retriever, and scorer is written directly.
- **Why:** three reasons. (1) **Transparency** — a LangChain chain is a black
  box of undocumented magic; our pipeline is readable line-by-line, which is
  exactly what a reviewer (or interviewer) wants. (2) **Control** — we choose
  the exact BM25 formula, the exact chunk boundaries, the exact RRF constant.
  (3) **Portfolio value** — the code *is* the deliverable; a thin wrapper
  around someone else's library demonstrates nothing. LangChain also churns its
  API across versions; ours can't break.

### 4.2 structlog instead of stdlib `logging`

- **Why:** stdlib logging is string-message oriented — you get prose like
  `"search completed: 5 results"` that is painful to grep/aggregate. structlog
  emits structured key-value events (`search_completed`, `results=5`,
  `mode=hybrid`) that parse directly into metrics dashboards. Same underlying
  output system — just structured. Logger type is pinned
  (`structlog.typing.FilteringBoundLogger`) so DI is type-correct.

### 4.3 pydantic-settings + `.env` instead of `os.environ` reads

- **Why:** `os.getenv` scattered through code is untyped, undocumented, and
  untestable. One `Settings` object with `Field(description=...)` gives
  compile-time-ish safety, a single `.env` (root) that secrets don't get
  committed, and an injectable config for tests. **Rule: no module reads
  `os.environ` directly.**

### 4.4 Domain errors + JSON envelope instead of bare exceptions

- **Why:** every failure becomes a typed `AppError` subclass
  (`NotFoundError`, `GuardrailError`, `ExternalServiceError`, …) with a stable
  snake_case code, serialised by global handlers into
  `{"error": {"code", "detail"}}`. The frontend normalises on exactly this
  shape; ops tooling matches on codes. Bare `HTTPException`s or ad-hoc bodies
  would scatter the contract across every route.

### 4.5 `BAAI/bge-small-en-v1.5` for embeddings

- **Why this model:** it is the workhorse of the embedding world — 384
  dimensions (fast, small), strong MTEB retrieval scores for its size, and a
  well-known name a reviewer recognises. `text-embedding-3-large` would give
  marginal quality for a big latency/cost/space hit; `bge-base` is the
  sweet spot for a self-hosted portfolio. **It is configurable** — a one-line
  `.env` change swaps it, which is the honest answer to "what if you wanted a
  better model".

### 4.6 ChromaDB instead of Qdrant / Pinecone / FAISS

- **Why:** Chroma is **Python-native and lightweight** — a library, not a
  server — so the default deployment is one process with local persistence
  (`chroma_db/`, volume-mounted in Docker). FAISS is a great index but has no
  persistence/metadata story out of the box; Qdrant/Pinecone mean running
  another service (or a vendor) just to search. The **interface is an ABC**
  (`VectorStore`), so swapping to Qdrant later is a matter of writing one
  class — the retrieval layer never knows.

### 4.7 Hand-rolled Okapi BM25 instead of `rank-bm25`

- **Why:** BM25 is a formula — `score = Σ idf(qi) · f(qi,D)·(k1+1) /
  (f(qi,D) + k1·(1−b+b·|D|/avgdl))`. Using a library for that hides the
  mechanism and adds a dependency. Hand-rolling it (a `_BM25Index` with a
  `[a-z0-9]+` tokenizer, stopwords, `k1=1.5`, `b=0.75`) keeps the no-framework
  rule and makes the trade-offs (index rebuilt per query — O(n), fine at
  portfolio scale) explicit and documented in the module.

### 4.8 tiktoken for token counting

- **Why:** the LLM context window is measured in tokens, not characters.
  tiktoken's `cl100k_base` is the same BPE family OpenAI models use, so counts
  are close to the model's own view — far better than `len(text.split())`.
  It's lazy-loaded and injectable (tests use a fake), and `truncate` enforces
  budgets deterministically.

### 4.9 OpenAI-compatible HTTP + httpx instead of an SDK

- **Why:** the provider is OmniRouter, but the *protocol* is OpenAI-compatible —
  a de-facto standard. Talking to it with **httpx** (already a FastAPI
  dependency, async, SSE-capable) avoids pinning to `openai`/`langchain`
  SDKs. Retries with exponential backoff on transport errors + 429/5xx are
  hand-written, and the API key lives only in the `Authorization` header, never
  in logs or error messages.

### 4.10 Regex-table guardrails instead of an LLM judge

- **Why:** guardrails run on **every** request before the LLM spends money.
  Regex tables are deterministic, instant, and testable (30 tests); an
  LLM-based judge is slow, flaky, and costs tokens. The honest limitation:
  regex misses clever paraphrases — that's why it's input **and** output, and
  a model-based judge can be layered in later. Patterns are injectable so the
  policy is a config, not hardcoded.

### 4.11 Stdlib HS256 JWT + PBKDF2 instead of passlib / python-jose

- **Why:** the spec chose minimal dependencies and "understood algorithms."
  HS256 (HMAC-SHA256 over base64url JSON) is ~40 lines; PBKDF2-HMAC-SHA256 with
  a per-password salt and embedded iterations is ~30. Using `passlib`/`jose`
  would add two more packages and their config surface for the same result.
  Timing side-channels are closed properly: constant-time compare
  (`hmac.compare_digest`) and a **dummy hash computed once per process** so an
  unknown username takes the same time as a wrong password.

### 4.12 Stdlib `sqlite3` instead of SQLAlchemy

- **Why:** the relational surface is tiny — sessions and messages, two tables.
  SQLAlchemy's ORM (and Alembic migrations) would be a large dependency to
  manage shapes that `sqlite3` handles with ~100 lines of parameterised SQL.
  The one subtlety is engineered correctly: SQLite `:memory:` is
  **per-connection**, so `Database` holds **one persistent connection**
  (`check_same_thread=False`, WAL, busy_timeout) and every op uses a `with
  conn:` transaction.

### 4.13 Deterministic eval metrics + optional ragas

- **Why:** evaluation must run in CI and mean the same thing every run. Our
  RAGAS-style metrics (`context_precision`, `context_recall`, `faithfulness`,
  `answer_relevancy`) are pure functions — no models, no network. ragas itself
  is **allowed for metrics but optional**: a lazy wrapper that raises
  `ExternalServiceError` if not installed, with an injectable runner so tests
  never import it. "Bring your own judge" is a config, not a rewrite.

### 4.14 Custom CSS instead of a UI framework

- **Why:** the SPA is five screens. Bootstrap would add a large stylesheet and
  class tax for layouts a couple of hundred lines of CSS covers. Hand-rolled
  CSS keeps the bundle small (227 KB built) and the look intentional.

### 4.15 nginx reverse proxy + Vite proxy, relative `/api/v1`

- **Why:** the client uses a **relative** base URL (`/api/v1`). In dev, Vite
  proxies `/api` → backend (no CORS); in prod, nginx does the same. One built
  bundle works in both. `proxy_buffering off` on the nginx location is the
  critical detail for SSE — buffered proxies swallow the stream.

---

## 5. The hybrid methods, and why

The project uses hybridisation in three places. This is deliberate, not
decoration — each one solves a real failure mode of a single method.

### 5.1 Hybrid retrieval (semantic + BM25 → RRF)

**Why hybrid at all?** Semantic (vector) and lexical (BM25) search have
complementary failure modes:

- Vector search fails on **exact terms, acronyms, IDs** — "RMSE-0092" embeds
  nowhere near a paraphrase of it.
- BM25 fails on **paraphrase, synonym, and intent** — "how do I tune the
  latency of my model?" won't match a doc that says "response-time
  configuration."

A single method ranks the right document low in exactly the cases the other
handles. Fusion fixes that.

**Why RRF and not weighted score averaging?** Two backends produce scores on
incomparable scales (cosine in `[-1,1]`, BM25 in `(0,∞)`). Averaging requires
calibrating those scales — fragile and deployment-specific. **Reciprocal Rank
Fusion discards raw scores and fuses on ranks only**:

```
score(d) = Σ_backends  1 / (k + rank(d))     (k = 60)
```

No calibration, no scale normalisation, deterministic. `k=60` is the standard
smoothing constant from the RRF literature. The `fuse()` function is **pure and
unit-tested** (dedupe, deterministic id tie-break, 6-decimal rounding), and
each backend fetches `hybrid_candidates` (default 20) so fusion sees enough
context before trimming to `top_k`.

### 5.2 Reranking: a second, more expensive hybrid stage

Bi-encoder cosine similarity is a **coarse** first pass — each text is encoded
independently. A **cross-encoder** (`BAAI/bge-reranker-base`) attends to
query+candidate *together*, so it scores relevance far more accurately — but it
is too slow to run over the whole corpus. The hybrid pattern is:

```
coarse recall (hybrid retrieval, cheap) → precise re-rank (cross-encoder, expensive, top-k only)
```

This two-stage "recall then precision" design is the standard answer to the
quality/latency trade-off, and the `RerankRetriever` shows it can be bolted on
with zero pipeline changes (the facade just registers another mode).

### 5.3 Deterministic + model-judged evaluation

Metrics are deterministic by default (CI-safe), but `faithfulness` and
`answer_relevancy` accept injectable `splitter`/`support`/`similarity`
callables, and ragas is available through a lazy wrapper. So the **evaluation
"hybrid"** is: fast deterministic checks everywhere, deeper model-based judges
where you want them — without changing call sites.

---

## 6. Honest trade-offs and limitations

A portfolio that claims "production-grade" should state its limits:

- **BM25 index rebuilt per query** — O(n) in the corpus. Fine at this scale and
  always-fresh (a real win for correctness), but a large corpus would want an
  incremental index.
- **Regex guardrails can be evaded** by clever paraphrase; they are a
  deterministic first line, not a complete defence. Input + output checking
  limits blast radius.
- **tiktoken counts the OpenAI BPE**, which approximates (not exactly equals)
  a custom LLM's tokenizer. Budgets therefore carry a safety margin.
- **ChromaDB local** means single-node scale; the `VectorStore` ABC is the
  escape hatch to a distributed store.
- **Single admin account** — one seeded user; a real deployment would add
  multi-user, roles, refresh tokens, and rate limiting.
- **No auto-deploy** — `deploy.yml` validates and builds; CD hooks are the
  clearly-marked next step.

---

## 7. Where to go next (the extension paths)

- **Scale:** swap `VectorStore` impl, incremental BM25 index, PostgreSQL for
  chat state.
- **Quality:** model-based guardrail judge, better eval dataset, RRF `k`
  tuning, embedding model swap (config-only).
- **Ops:** refresh tokens + multi-user, rate limiting, structured log
  shipping, real CD (compose push / terraform).

---

*Appendix — the one-line answers to "why not X?":*

- **LangChain?** Black box, churny, and the code itself is the deliverable.
- **Qdrant/Pinecone?** A server/vendor where a library suffices at this scale.
- **FAISS?** No persistence/metadata out of the box.
- **SQLAlchemy?** Two tables don't justify an ORM.
- **passlib/jose?** The algorithms are 70 lines of stdlib.
- **Bootstrap?** Five screens don't justify a framework.
- **LLM-based guardrails?** Slow, flaky, costly on the hot path.
- **Weighted score fusion?** Incomparable scales; RRF needs none.
