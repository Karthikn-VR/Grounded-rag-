# Production RAG — Build Manual & Roadmap

This file is the **operating manual** for building this project phase by phase. Read it fully before starting work. It records the owner's decisions, the conventions every phase must follow, and a self-prompt for each remaining phase so a fresh session can pick up mid-build without re-deriving context.

> Rule of thumb when you're here: this is a **deliberate, portfolio-grade, 20-phase build**. One phase per session. Never barrel ahead to the next phase — implement, verify, stop, report.

---

## 1. Project snapshot

A production-grade Retrieval-Augmented Generation (RAG) system:

- **Backend**: FastAPI + structlog + pydantic, hand-rolled pipeline (the owner explicitly chose **no LangChain** — every loader/chunker/retriever is written directly).
- **Models**: Pydantic for API/domain models; `dataclasses` for internal records.
- **Retrieval stack**: embeddings (sentence-transformers, deferred install) → ChromaDB vector store → semantic + BM25 → hybrid (RRF) → cross-encoder rerank → prompt + LLM.
- **Stack specifics** (from `.env`/settings): model `BAAI/bge-small-en-v1.5` (384-dim), LLM via an OpenAI-compatible `omnirouter` endpoint (`llm_model=qwen3-coder`), Chroma local persistence.
- **Python 3.14** on Windows. Venv: `backend/.venv`. Always run Python as `.venv/Scripts/python.exe` (never bare `python`).

## 2. Build status board

| # | Phase | Status |
|---|-------|--------|
| 1 | Config, logging, exceptions, health route, DI | ✅ done + verified |
| 2 | Document ingestion (loaders, cleaner, parser, metadata, pipeline) | ✅ done + verified |
| 3 | Chunking (recursive, page- + heading-aware) | ✅ done + verified |
| 4 | Embeddings (lazy model, batching, LRU cache, error handling) | ✅ done + verified |
| 5 | ChromaDB vector store (interface + Chroma impl) | ✅ done + verified |
| 6 | Semantic retrieval | ✅ done + verified |
| 7 | BM25 keyword retrieval | ✅ done + verified |
| 8 | Hybrid retrieval + RRF fusion | ✅ done + verified |
| 9 | Reranking (cross-encoder) | ✅ done + verified |
| 10 | Prompt builder + tokenizer | ✅ done + verified |
| 11 | LLM service | ✅ done + verified |
| 12 | Guardrails | ✅ done + verified |
| 13 | Citations / structured response | ✅ done + verified |
| 14 | Chat service + memory + database | ✅ done + verified |
| 15 | API routes + DI wiring | ✅ done + verified |
| 16 | Auth (JWT) | ✅ done + verified |
| 17 | Frontend (React/Vite) | ✅ done + verified |
| 18 | Evaluation (RAGAS + benchmarks) | ✅ done + verified |
| 19 | Docker + CI/CD | ✅ done + verified |
| 20 | Lint config, observability, repo polish | ✅ done + verified |

**Test count is 297 passing** (36 ingestion + 21 chunking + 15 embeddings + 26 vector store + 13 retrieval + 17 bm25 + 12 hybrid + 12 reranker + 20 prompts + 13 llm + 30 guardrails + 10 citations + 16 chat + 9 api + 19 auth + 28 evaluation), **strict** ruff clean across `app tests` (`ruff.toml` selects F/E/W/I/UP/B/SIM/RUF/C4/RET/PLC/PERF, E501 ignored), `create_app()` boots. The repo is git-initialized (first commit `93eb022`); `.env.example`, README, `docs/`, `.pre-commit-config.yaml`, and CI workflows are all in place. Every claim is backed by a test — keep it that way.

## 3. Build contract (applies to every phase)

1. **One phase per session.** Implement, verify, then STOP and report. Do not start the next phase unprompted.
2. **DI-style services**: `Service(settings, logger, *, injectable_factory=None)` — never module globals, never service-locator. Heavy/model dependencies are **lazy-loaded on first use and injectable via factory** so tests substitute a deterministic fake and CI never touches a real model.
3. **Logger type**: `structlog.typing.FilteringBoundLogger`; obtain via `structlog.get_logger(...)`. Log events with `snake_case` event names (`document_ingested`, `collection_ensured`).
4. **Domain errors**: raise `AppError` subclasses from `app/core/exceptions.py` (`NotFoundError`, `ValidationError`, `ExternalServiceError`, `ConflictError`, `IngestionError`…) — never bare `Exception`, never return error payloads. Handlers in `main.py` serialize them into `{"error": {"code", "detail"}}`.
5. **Settings**: every phase adds its config knobs to `app/config/settings.py` (typed, with `Field(description=...)`, defaults imported from `constants.py`) AND to the root `.env` under a `# --- <Phase> ---` comment. Never read `os.environ` directly.
6. **Tests**: one `tests/test_<feature>.py` per phase, pytest, run from `backend/` (pytest.ini sets `pythonpath = .`, `testpaths = tests`; `conftest.py` silences structlog to WARNING). Fixtures are built **in-test** — no binary/golden files. Include at least one **integration test** exercising the real pipeline.
7. **Lint**: `ruff check app tests` from `backend/` must pass. Since Phase 20, `backend/ruff.toml` runs a **strict ruleset** (`select` = F, E, W, I, UP, B, SIM, RUF, C4, RET, PLC, PERF) with E501 ignored (long literal lines are fine) and the FastAPI `Depends` exception. Intended lazy imports carry `# noqa: PLC0415` on the opening `from X import (` line.
8. **Heavy deps are opt-in**: torch/sentence-transformers (~2GB) and cross-encoders are NOT installed by default. **Ask the owner before installing anything heavy.** The embedding model loads lazily so the app and tests run without it. (chromadb ~300MB IS installed — the owner approved.)
9. **Chunks are the unit of retrieval**: every `Chunk` carries `page` + `section` metadata — preserve these into vector-store metadata so later phases can filter and cite.
10. **No LangChain, no orchestration frameworks.** Hand-rolled code, well-typed, docstringed, matching the surrounding style.

## 4. How to verify any phase

From `backend/`:

```bash
.venv/Scripts/python.exe -m pytest tests/test_<phase>.py -v   # new tests
.venv/Scripts/python.exe -m pytest                            # full suite (no regressions)
.venv/Scripts/python.exe -m ruff check app tests              # lint clean
.venv/Scripts/python.exe -c "from app.main import create_app; print(create_app().title)"
```

Report: what was built (file table), what was verified (test count, ruff, boot), any bugs caught, and the next phase.

---

## 5. Roadmap — phases 6–20

Each block is a self-prompt: goal → files → design guidance → verify. Follow the Build Contract and the patterns already established (look at `ingestion/chunker.py`, `core/embeddings.py`, `vectorstore/chroma.py` for the house style).

### Phase 6 — Semantic retrieval
**Goal:** turn a natural-language query into ranked chunks via embeddings + cosine search.

- `app/retrieval/semantic.py` — `SemanticRetriever(settings, logger, embedder, store)` (or construct internally, DI-style): embed query → `store.search(collection, vector, top_k, where=…)`.
- `app/retrieval/retriever.py` — a `Retriever` facade selecting strategy by `settings.retrieval_mode` (semantic | bm25 | hybrid), owning collection-name + filter plumbing.
- Reuse `EmbeddingService` and `ChromaVectorStore` as-is; return `VectorSearchResult` objects (scores already are similarity, higher = better).
- Add settings: `retrieval_mode`, `default_top_k` (constants already has `DEFAULT_TOP_K = 5`), `collection` default (settings has `vector_collection`).
- **Verify**: unit tests with an EphemeralClient store + fake embedder (one-hot vectors, exact-match-first ordering, metadata `where` narrowing), plus an integration test: ingest→chunk→embed→store→search a real query.

### Phase 7 — BM25 keyword retrieval
**Goal:** lexical/keyword fallback for exact terms, acronyms, and IDs.

- `app/retrieval/bm25.py` — `BM25Retriever`. Corpus = chunk texts of a collection; build an in-memory index (hand-rolled BM25 scoring or `rank_bm25` if the owner approves the dependency — prefer hand-rolled per the no-framework rule). Tokenize with a small word tokenizer (`app/core/tokenizer.py` stub, or local regex).
- Decide index lifetime: rebuild per query is O(n) and fine for a portfolio; document the tradeoff.
- Returns ranked chunk ids/texts with a score; normalize to a `VectorSearchResult`-compatible shape so Phase 8 can fuse.
- **Verify**: rank a known small corpus; term-frequency ordering; case/stopword handling; a keyword hit that vector search would miss.

### Phase 8 — Hybrid retrieval + RRF
**Goal:** fuse semantic + BM25 rankings via Reciprocal Rank Fusion.

- `app/retrieval/hybrid.py` — `HybridRetriever`: run both, merge with `score = Σ 1/(k + rank)` (k ≈ 60). Re-rank fused list. `constants.DEFAULT_HYBRID_CANDIDATES = 20` already exists — fetch more candidates from each backend before fusing, then trim to `top_k`.
- **Verify**: fused ordering beats either alone on a fixture where one backend ranks the right doc low; tie-breaking determinism.

### Phase 9 — Reranking (cross-encoder)
**Goal:** precision boost on the top candidates with a cross-encoder.

- `app/retrieval/reranker.py` — `Reranker(settings, logger, *, model_factory=None)` — **mirror `EmbeddingService` exactly**: lazy-load a cross-encoder (`BAAI/bge-reranker-base` or `cross-encoder/ms-marco-MiniLM-L-6-v2`) via an injectable factory, batch `(query, candidate)` pairs, sort by relevance score. **Ask before installing the model weights/deps.**
- Wire into the facade so `retrieval_mode=rerank` runs hybrid → rerank top-k.
- **Verify**: with a fake factory, candidate ordering flips to match fake scores; lazy load; ExternalServiceError on load/encode failure.

### Phase 10 — Prompt builder + tokenizer
**Goal:** assemble a context budget-aware prompt from retrieved chunks.

- `app/core/tokenizer.py` — tokenizer with an injectable/lazy encoder (e.g. tiktoken or the LLM's tokenizer); `count_tokens(text)`, `truncate(text, max_tokens)`.
- `app/core/prompts.py` — `PromptBuilder`: build a system/user prompt from a `ChatMessage`-style input + ranked chunks, **packing chunks into the context window up to a token budget** (respect `llm_max_tokens` / a new `max_context_tokens` setting), cutting lowest-ranked chunks first; include per-chunk source metadata for citations.
- **Verify**: token counting with a fake tokenizer; budget packing drops the right chunks; prompt structure is deterministic.

### Phase 11 — LLM service
**Goal:** talk to the configured LLM provider (OpenAI-compatible).

- `app/core/llm.py` — `LLMService(settings, logger, *, client_factory=None)`: async streaming + non-streaming chat completion against `llm_base_url` (omnirouter). Use `httpx` (already a FastAPI dependency) — no extra framework. Honor `llm_temperature`, `llm_request_timeout_seconds`, `llm_max_retries` (all already in settings) with backoff.
- Translate transport/HTTP errors → `ExternalServiceError`; non-2xx → a clear error; never leak the API key.
- **Verify**: with a fake client factory (no network), request shape (model, temperature, messages) is correct; timeout/retry behavior; error wrapping.

### Phase 12 — Guardrails
**Goal:** block prompt injection and filter unsafe content.

- `app/chat/guardrails.py` (or under `core/`) — `Guardrails`: input checks (prompt-injection patterns, disallowed instructions, jailbreak heuristics, length caps) and output checks (refusals, PII, forbidden topics). Pure, table-driven functions → easy to test.
- **Verify**: a battery of adversarial inputs (injection, jailbreak, exfiltration) → blocked; benign queries → passed; deterministic.

### Phase 13 — Citations
**Goal:** every answer cites its sources.

- `app/models/response.py` — `Citation` (document_id, document title, page, section, snippet) and `RAGResponse` (answer, citations, used_chunks, latency, model).
- `PromptBuilder`/LLM post-processing: extract citation markers from the answer, map to the retrieved chunks' metadata.
- **Verify**: chunk metadata (`page`, `section`, `source_name`) flows into citations correctly; the response model serializes cleanly.

### Phase 14 — Chat service + memory + database
**Goal:** multi-turn conversation with history.

- `app/database/connection.py` + `app/database/models.py` — SQLite via SQLAlchemy (or stdlib `sqlite3` if the owner prefers — ask); tables: sessions, messages, documents, chunks.
- `app/chat/service.py` + `app/models/chat.py` — `ChatService`: conversation loop (history → retrieve → rerank → prompt → LLM → respond), persisting messages, windowed history summarization.
- **Verify**: in-memory/tmp DB; multi-turn context actually improves the answer (fake LLM); persistence round-trip.

### Phase 15 — API routes + DI
**Goal:** expose the pipeline over HTTP.

- `app/api/routes/documents.py` — upload (validate `max_upload_bytes`, `SUPPORTED_EXTENSIONS`, stream to `data/uploads`), list, delete (also delete from vector store via `document_id` where-filter), background ingestion.
- `app/api/routes/search.py` — `/search` (top-k, filters); `app/api/routes/chat.py` — `/chat` (streaming).
- Build a real DI container in `app/api/dependencies.py` (or `app/container.py`): single `Settings`, `Logger`, `EmbeddingService`, `ChromaVectorStore`, retrievers, `LLMService`, `ChatService`. **All the Phase 1–5 services are already DI-shaped for this.**
- **Verify**: FastAPI TestClient end-to-end — upload a real doc → wait for ingestion → search → chat; error envelopes for oversized/unsupported uploads; `Depends` already whitelisted in ruff.toml.

### Phase 16 — Auth
**Goal:** JWT login protecting the API.

- `app/api/routes/auth.py` — `/auth/token` issuing JWTs (`secret_key`, `access_token_expire_minutes` already in settings); password hashing (bcrypt/passlib or stdlib — ask); a `get_current_user` dependency; protect non-health routes.
- **Verify**: token issue/expiry/refresh, wrong-password rejection, protected vs public routes.

### Phase 17 — Frontend
**Goal:** a working React (Vite) client.

- `frontend/` — pages: Upload, Chat, Search, Documents; API client service; minimal styling. Keep it functional over fancy.
- **Verify**: `npm run build` passes; manually exercise upload → chat against a running backend.

### Phase 18 — Evaluation
**Goal:** measure RAG quality.

- `app/evaluation/` — `metrics.py` (compute faithfulness, answer relevancy, context precision/recall from ground truth), `ragas_eval.py` + `benchmark.py` (run a dataset, produce a report). RAGAS is an allowed external library for metrics (not part of the retrieval pipeline).
- **Verify**: a tiny ground-truth dataset produces sensible scores; the benchmark writes a reproducible report.

### Phase 19 — Docker + CI
**Goal:** reproducible deploy + CI.

- Dockerfiles (backend, frontend) + `docker-compose.yml` (exists, polish it), `.github/workflows/` — test, ruff, rag_eval, deploy jobs. Wire volume mounts (`chroma_db`, `data`).
- **Verify**: `docker-compose up --build` boots and serves health; workflows are syntactically valid.

### Phase 20 — Lint config + polish + repo hygiene
**Goal:** final hardening.

- Turn on a **strict ruff ruleset** (`[tool.ruff.lint] select` for F, E, W, I, UP, B, SIM, RUF…) in a `pyproject.toml` or extend `ruff.toml`; fix everything it surfaces; add pre-commit.
- `git init` (the repo is **not yet a git repository** despite `.gitignore`/`.github`), first commit; create `.env.example`; complete `README.md` and the empty `docs/*.md`; **remove the stray `sample` file at repo root** (an old Phase-1 report, 11 KB); delete dead deps from `requirements.txt` (langchain/openai/qdrant/python-json-logger are likely unused — verify against imports).
- **Verify**: full suite + ruff strict + a clean one-command setup from a fresh clone.

---

## 6. Known gotchas (learned the hard way — read before writing tests)

- **chromadb `System` is a process-level singleton.** Every `EphemeralClient()` shares one in-memory store — tests pollute each other. Isolate per test: `EphemeralClient(settings=chromadb.config.Settings(allow_reset=True))` then `client.reset()` before use. Collection names must be 3–512 chars.
- **chromadb raises `InvalidArgumentError`** (not `InvalidDimensionException`) on a dimension mismatch; `chromadb.errors.NotFoundError` on a missing collection. Query results are **nested lists** (`ids=[['a','b']]`); returned vectors are numpy — coerce with `float()` before returning to callers.
- **structlog's stdout handle is fixed at configure time**, so `capsys` cannot capture service warnings. Inject a logger stub (a tiny class with `info/warning`) into the service under test instead.
- **Don't put `# noqa: BLE001` on `except Exception as exc:` lines** — ruff flags it as RUF100 (unused) because BLE001 doesn't fire on the `as exc` form. Broad excepts wrapping into domain errors pass lint as-is.
- **Windows**: run everything through `.venv/Scripts/python.exe`. Git Bash is the shell here.
- **Heavy deps verified installable on Python 3.14** (torch 2.13, sentence-transformers 3.4, chromadb 1.5.9) but torch/cross-encoders are deferred — ask the owner before installing.
- **Chroma rejects empty metadata** — `store.add`/`upsert` with `metadata={}` raises `ExternalServiceError` ("Expected metadata to be a non-empty dict"). Records must always carry at least one metadata attribute (page/section are fine).
- **Installed ruff (0.16.1) enforces SIM/PLC rules on top of the classic defaults** — it flags SIM905 (prefer a list literal over `str.split()` to build a container) and PLC0206 (iterate a dict with `.items()`). Write code that preempts these; `ruff check app tests` gates every phase.

## 7. Durable record

Session-level facts and decisions live in the memory directory:
`C:\Users\karth\.claude\projects\C--Users-karth-Desktop-Production-Rag\memory\production-rag-build.md` — check it after each phase completes and update it (status board + any new gotchas).
