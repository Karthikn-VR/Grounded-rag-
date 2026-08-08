# tests — the pytest suite

297 tests that prove every phase of the build. One file per feature area,
mirroring the `app/` layout. The contract is: **every claim the project makes
is backed by a test** — retrieval ordering, error envelopes, auth, guardrails,
lazy loading, benchmark scoring — all verified deterministically and offline.

Fixtures are **built in-test** (no binary/golden files): a minimal PDF is
generated with computed xref offsets, DOCX via python-docx, fake embedders /
LLM clients / tokenizers / rerankers are injected through the DI factories.
Heavy dependencies (torch, sentence-transformers, tiktoken, ragas) are never
imported by the suite.

## Running

```bash
cd backend
.venv/Scripts/python.exe -m pytest        # full suite
.venv/Scripts/python.exe -m pytest tests/test_retrieval.py -v
.venv/Scripts/python.exe -m ruff check app tests
```

## Files

### `conftest.py` — shared fixtures
- **Use:** a single session-scoped, autouse fixture that configures structlog
  at `WARNING` level so service logs don't drown test output.
- **Why it's here:** pytest discovers it automatically; every test benefits
  without repeating logging setup.
- **If missing:** test output becomes noisy (ingestion/chat services log at
  INFO), and `configure_logging` would be invoked from multiple places.
- **What it contributes:** quiet, deterministic test runs.
- **How it works:** `@pytest.fixture(scope="session", autouse=True)` running
  `configure_logging(Settings(log_level="WARNING"))`.

### `test_ingestion.py` — ingestion pipeline (36 tests)
Loaders (PDF/DOCX/MD/TXT), text cleaner, metadata extraction, parser
page/offset mapping, and the full `IngestionPipeline`. Verifies malformed input
errors, encoding fallbacks, and that parsing preserves page + heading
structure.

### `test_chunking.py` — chunker (21 tests)
Heading-aware + page-aware splitting, recursive long-text splitting, chunk
bounds, and that metadata (`page`, `section`) survives into each `Chunk`.

### `test_embeddings.py` — embedding service (15 tests)
Lazy model loading, batch encoding, the bounded LRU cache, dimension-mismatch
warning, and `ExternalServiceError` on load/encode failure — all with a fake
model injected via the factory.

### `test_vectorstore.py` — Chroma vector store (26 tests)
CRUD round-trips on an isolated `EphemeralClient`, metadata filters
(`$and`/`$or`/comparison ops), dimension guard, sanitised metadata, and error
translation (`NotFound` / `ExternalService` / `Validation`). Encodes the
chromadb process-singleton gotcha (per-test `client.reset()`).

### `test_retrieval.py` — semantic retrieval (13 tests)
Embed-then-search ordering with one-hot fake vectors, top-k truncation,
collection plumbing, metadata `where` narrowing, and validation of bad args.

### `test_bm25.py` — BM25 retrieval (17 tests)
Hand-rolled Okapi BM25 over a known corpus: term-frequency ordering,
case/stopword handling, IDF behaviour, and a keyword hit that vector search
would miss. Index freshness (rebuilt per query) is asserted.

### `test_hybrid.py` — hybrid + RRF fusion (12 tests)
The pure `fuse()` function: rank contributions, dedupe, deterministic tie-break,
score rounding; plus `HybridRetriever` candidate fetching and trimming, and a
fixture where fusion beats either backend alone.

### `test_reranker.py` — cross-encoder reranking (12 tests)
With a fake model factory: candidate ordering flips to match the fake scores,
lazy load, batch size plumbing, and `ExternalServiceError` on load/predict
failure. Real weights are never loaded.

### `test_prompts.py` — prompt builder + tokenizer (20 tests)
Budget-aware packing (drops lowest-ranked chunks first, skips oversized chunks
so smaller ones behind still fit), source formatting
(`name, p.N, §Section`), token-count/truncate behaviour with a fake encoder.

### `test_llm.py` — LLM service (13 tests)
With a fake httpx client (no network): request payload shape (model,
temperature, messages), retry/backoff on 429/5xx, SSE streaming parse, and
error wrapping into `ExternalServiceError` without leaking the API key.

### `test_guardrails.py` — guardrails (30 tests)
A battery of adversarial inputs (injection, jailbreak, exfiltration, length) →
blocked; benign queries → passed. Deterministic, table-driven.

### `test_citations.py` — citation extraction (10 tests)
`[n]` markers map to the correct chunks, dedupe, out-of-range markers ignored,
240-char snippet truncation.

### `test_chat.py` — chat service + memory + DB (16 tests)
Multi-turn context flows into the prompt, both turns persist, sessions
create/get/list/delete, guardrail errors abort before the LLM, and streaming
emits `session`/`delta`/`done` events (fake LLM).

### `test_api.py` — HTTP API end-to-end (9 tests)
FastAPI `TestClient`: health is public, protected routes return 401 without a
token, upload → background index → search → chat round-trip against real
services (fake embedder/LLM), and error envelopes for oversized / unsupported
uploads.

### `test_auth.py` — authentication (19 tests)
Token create/verify/expiry, wrong-password rejection, constant-time dummy-hash
behaviour for unknown users, malformed/expired bearer rejection, PBKDF2 hash
round-trip.

### `test_evaluation.py` — evaluation suite (28 tests)
Deterministic metrics (context precision/recall, faithfulness, answer
relevancy), the lazy RAGAS wrapper (fake runner — ragas never imported), and
the async `BenchmarkRunner` producing a reproducible JSON/Markdown report.

## What happens if a test file is missing

The corresponding phase loses its proof. The full-suite run would still pass,
but a regression in that area would go undetected — violating the project
contract that every capability is verified. CI runs the whole suite, so a
missing file is also a CI gap.
