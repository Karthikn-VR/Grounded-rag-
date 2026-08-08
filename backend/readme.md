# backend — FastAPI RAG service

The Python side of the project. This is where the entire RAG pipeline lives:
document ingestion, chunking, embedding, vector storage, retrieval (semantic /
BM25 / hybrid / rerank), prompt assembly, LLM calls, guardrails, citations,
multi-turn chat, evaluation, and the HTTP API that exposes it all.

It is a **pure FastAPI application** — no LangChain, no orchestration
framework. Every loader, chunker, retriever, and scorer is hand-written so the
code is fully under our control and readable by anyone reviewing it.

## What lives here

| Entry | Role |
| --- | --- |
| `app/` | The application package — all backend code (see `app/readme.md`). |
| `tests/` | The pytest suite — 297 tests proving every phase (see `tests/readme.md`). |
| `requirements.txt` | Production dependencies for the runtime image / local install. |
| `requirements-dev.txt` | Lightweight test-time dependency subset for CI (skips torch/ragas). |
| `ruff.toml` | Strict lint configuration that gates every commit. |
| `pytest.ini` | Pytest configuration (rootdir, import path, test paths). |
| `Dockerfile` | Production container image (Python 3.14 slim). |
| `.dockerignore` | Files excluded from the Docker build context. |

## Files

### `requirements.txt` — production dependency manifest
- **Use:** the exact package set the backend needs at runtime. Installed by the
  Dockerfile and by `pip install -r requirements.txt` for local runs.
- **Why it's here:** declares runtime dependencies explicitly (reproducible
  installs, no floating surprises). It intentionally includes the *heavy* deps
  (`torch`, `sentence-transformers`, `chromadb`) that the lazy-loading code
  imports on first use.
- **If missing:** nothing can be installed reproducibly; the Docker build and
  any fresh environment would fail.
- **What it contributes:** a single source of truth for what a running backend
  needs, so a fresh clone can go from zero to serving in one command.
- **How it works:** standard pip requirements format. During Phase 20 it was
  pruned of every dead dependency (langchain, openai, qdrant, ORMs, etc.) —
  what remains is the set actually imported by `app/`.

### `requirements-dev.txt` — CI/test dependency subset
- **Use:** installed by the GitHub Actions CI job instead of the full manifest.
- **Why it's here:** `requirements.txt` pulls in ~2 GB of torch + model
  weights. The tests never touch those (they use fake models via injectable
  factories), so CI uses a light subset and runs fast.
- **If missing:** CI would have to install the heavy deps just to run tests —
  slower and more fragile.
- **What it contributes:** fast, deterministic CI that still exercises the real
  pipeline shape.
- **How it works:** a curated list of the packages `tests/` actually imports
  (fastapi, pytest, httpx, chromadb, pypdf, python-docx, ruff, …) plus `pytest`
  tooling.

### `ruff.toml` — strict lint configuration
- **Use:** every commit must pass `ruff check app tests`.
- **Why it's here:** the project contract demands strict, portfolio-grade lint
  (`select` = F, E, W, I, UP, B, SIM, RUF, C4, RET, PLC, PERF).
- **If missing:** lint enforcement (and the pre-commit hook) would silently
  relax to defaults.
- **What it contributes:** machine-enforced code quality — unused imports,
  `B`-class bugs, simplification (`SIM`), typing (`UP`), perf patterns
  (`PERF`), and `PLC0415` lazy-import placement are all caught.
- **How it works:** a `[lint]` table that extends ruff's ruleset. Notable
  gotcha encoded here: selecting `E` re-enables `E501` (long lines), so
  `ignore = ["E501"]` is set explicitly at the `[lint]` level, and
  `extend-immutable-calls = ["fastapi.Depends"]` whitelists the FastAPI
  `Depends(...)` default-argument pattern.

### `pytest.ini` — pytest configuration
- **Use:** lets `pytest` run from the `backend/` directory without installing
  the package.
- **Why it's here:** sets `pythonpath = .` (so `app` is importable), declares
  `testpaths = tests`, and keeps the rootdir stable for cache/conftest.
- **If missing:** running `pytest` would need manual path setup or a package
  install.
- **What it contributes:** a one-command test workflow (`pytest`) that is also
  exactly what CI runs.
- **How it works:** standard pytest INI options; `tests/conftest.py` (session
  fixture) silences structlog so test output stays clean.

### `Dockerfile` — production container
- **Use:** builds the backend image that `docker compose` and `deploy.yml`
  ship.
- **Why it's here:** containerised deployment is part of the deliverable (Phase
  19); the healthcheck in `docker-compose.yml` hits the running image.
- **If missing:** compose and the deploy workflow would have nothing to build.
- **What it contributes:** a reproducible runtime image (`python:3.14-slim`,
  full `requirements.txt` — torch included, deliberately heavy), with
  `data/uploads` pre-created.
- **How it works:** multi-line Dockerfile: copy sources, install deps, run
  `uvicorn app.main:app` on `:8000`.

### `.dockerignore` — build-context filter
- **Use:** keeps caches, `.venv`, and local artifacts out of the Docker build
  context (smaller builds, no stale state).
- **Why it's here:** without it the image build would copy `.venv` and caches
  into every layer.
- **If missing:** images build slower and can embed stale bytecode.
- **What it contributes:** faster, cleaner image builds.
- **How it works:** standard dockerignore patterns (`__pycache__`, `.venv`,
  `.pytest_cache`, `.ruff_cache`, tests).
