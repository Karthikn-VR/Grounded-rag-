# Production RAG

A production-grade, **framework-free** Retrieval-Augmented Generation (RAG)
platform. FastAPI backend, React (Vite) frontend, hand-rolled ingestion →
chunking → embedding → hybrid retrieval → reranking → LLM pipeline, with
citations, guardrails, chat memory, JWT auth, and an evaluation suite.

Every retrieval component is written directly — no LangChain. Heavy model
dependencies (torch / sentence-transformers) load **lazily**, so the app and
its 297-test suite run without them.

## Features

- **Ingestion** — PDF, Markdown, TXT, DOCX loaders with heading/page metadata; recursive, page- and heading-aware chunking; background indexing.
- **Retrieval** — semantic (sentence-transformers + ChromaDB), BM25 lexical, hybrid **RRF fusion**, and cross-encoder **reranking**.
- **Answers** — context-budget-aware prompt packing, OpenAI-compatible LLM (OmniRouter), inline `[n]` **citations** with document/page/section.
- **Guardrails** — prompt-injection and jailbreak input checks, unsafe-content output checks.
- **Chat** — multi-turn sessions with persisted SQLite history.
- **Auth** — JWT bearer tokens (stdlib PBKDF2 password hashing), protected routes.
- **Frontend** — React/Vite SPA: Login, Chat (SSE streaming), Search, Upload, Documents.
- **Evaluation** — deterministic metrics (context precision/recall, faithfulness, answer relevancy) plus an optional RAGAS integration and a reproducible benchmark report.
- **Ops** — Docker Compose, GitHub Actions CI (tests / lint / frontend build / eval), pre-commit hooks.

## Architecture

```
Upload ─► Loader ─► Cleaner/Parser ─► Chunker ─► Embedder ─► ChromaDB
                                                                  │
Query ─► Guardrails ─► [semantic | bm25 | hybrid+RRF] ─► Rerank ─► Prompt
                                                                    │
Answer ◄─ Citations ◄─ Output guardrails ◄─ LLM (OmniRouter) ◄──────┘
        ▲
        └── multi-turn memory (SQLite) ─ session history
```

## Repository layout

```
backend/
  app/
    api/            HTTP routes + FastAPI DI container
    auth/           JWT service
    chat/           service, memory, guardrails, citations
    config/         settings, constants, logging
    core/           embeddings, llm, prompts, tokenizer, exceptions
    database/       SQLite connection + session store
    evaluation/     metrics, RAGAS wrapper, benchmark
    ingestion/      loaders, parser, cleaner, chunker, pipeline
    models/         Pydantic/domain models
    retrieval/      semantic, bm25, hybrid, reranker
    vectorstore/    Chroma implementation + interface
  tests/            297 tests (one file per phase)
frontend/           React (Vite) app — pages, API client, styling
docs/               architecture, API, retrieval, deployment, evaluation
.github/workflows/  CI + deploy workflows
```

## Quickstart (Docker)

```bash
cp .env.example .env        # then fill in LLM keys
docker compose up --build
# Backend  → http://localhost:8000   (API docs: /api/v1/docs)
# Frontend → http://localhost:3000
```

Log in with the credentials in `.env` (`AUTH_USERNAME` / `AUTH_PASSWORD`, default
`admin` / `admin`), upload a document, then chat with it.

## Local development

Backend (Windows / Python 3.14):

```bash
cd backend
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt   # light, for tests/lint
.venv/Scripts/python.exe -m pytest                                 # full suite
.venv/Scripts/python.exe -m ruff check app tests                   # strict lint
.venv/Scripts/python.exe -m uvicorn app.main:app --reload          # run the API
```

Install the **full** runtime set (`requirements.txt`) only when you need real
embeddings/reranking — it pulls in torch (~2 GB).

Frontend:

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173 (proxies /api to the backend)
npm run build
```

## Configuration

All knobs live in `.env` (typed in `backend/app/config/settings.py`). See
`.env.example` for the full list — LLM endpoint/model, embedding model,
retrieval mode (`semantic | bm25 | hybrid | rerank`), chunk sizes, guardrail
limits, auth, evaluation report dir, and more.

## Documentation

- [Architecture](docs/architecture.md) — services, dependency injection, lazy model loading.
- [API](docs/api.md) — endpoints, request/response shapes, error envelope, auth.
- [Retrieval](docs/retrieval.md) — strategies, RRF fusion, reranking, filters.
- [Evaluation](docs/evaluation.md) — metrics, RAGAS, running a benchmark.
- [Deployment](docs/deployment.md) — Docker, CI/CD, health checks, volumes.

## Build status

| # | Phase | Status |
|---|-------|--------|
| 1–16 | Config → Auth | ✅ done + verified |
| 17 | Frontend (React/Vite) | ✅ done + verified |
| 18 | Evaluation (metrics + RAGAS + benchmark) | ✅ done + verified |
| 19 | Docker + CI/CD | ✅ done + verified |
| 20 | Lint config + polish + repo hygiene | ✅ done + verified |

## License

MIT — see [LICENSE](LICENSE).
