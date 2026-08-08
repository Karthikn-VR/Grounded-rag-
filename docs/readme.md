# docs — the written documentation

The project's docs, written as part of Phase 20 (repo polish). They read top to
bottom as an onboarding path: how the system is built → what the API looks like
→ how retrieval works → how quality is measured → how it ships.

## Files

### `architecture.md` — how the system is built
- **Use:** the layered architecture, the `Service(settings, logger, *, factory)`
  DI shape, the `app/api/dependencies.py` composition root, lazy heavy deps,
  data flow, error model, and the chat/stream request lifecycle.
- **Why it's here:** answers "how does all this fit together" in one place.
- **If missing:** readers must reverse-engineer the wiring from code.
- **What it contributes:** the mental model that makes every other doc and file
  comprehensible.

### `api.md` — the HTTP contract
- **Use:** documents every endpoint (`/health`, `/auth/token`, `/documents`,
  `/search`, `/chat`, `/chat/stream`), the auth model, and the `{"error":
  {"code", "detail"}}` envelope.
- **Why it's here:** API consumers (the frontend, ops, evaluators) need the
  contract.
- **If missing:** no single reference for request/response shapes or error codes.
- **What it contributes:** the machine-readable agreement between client and
  server.

### `retrieval.md` — how retrieval works
- **Use:** explains the four modes (semantic / BM25 / hybrid+RRF / rerank), the
  shared `VectorSearchResult` semantics, and why chunks are the unit of
  retrieval.
- **Why it's here:** retrieval is the technical heart; its trade-offs deserve
  prose.
- **If missing:** the "why hybrid, why RRF" reasoning is undocumented.
- **What it contributes:** the design rationale behind the retrieval stack.

### `evaluation.md` — how quality is measured
- **Use:** the four metrics, the optional RAGAS wrapper, the benchmark runner,
  and how to interpret the numbers.
- **Why it's here:** an eval suite nobody understands is worse than none.
- **If missing:** scoring output is meaningless to a reader.
- **What it contributes:** the interpretation guide (what 1.0 means per metric).

### `deployment.md` — how it ships
- **Use:** Docker Compose layout, volumes, environment variables, the CI/CD
  workflows, and the local production-like run.
- **Why it's here:** deployment knowledge must not live only in a head.
- **If missing:** the compose/CI setup is undiscoverable.
- **What it contributes:** the run-and-ship playbook (copy `.env.example`,
  `docker compose up --build`, healthcheck).
