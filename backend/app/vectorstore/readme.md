# vectorstore — the storage contract + ChromaDB implementation

The persistence layer for embeddings. The interface (`VectorStore` ABC +
`VectorRecord`/`VectorSearchResult`/`MetadataFilter`) defines *what* the
retrieval layer needs; `ChromaVectorStore` is the concrete ChromaDB-backed
implementation. Retrieval depends only on the abstraction, so the store is
swappable.

ChromaDB was chosen for its **Python-native, lightweight, locally persistent**
profile — no separate server for the portfolio default; `docker-compose.yml`
mounts `chroma_db/` as a volume so vectors survive rebuilds.

## Files

### `__init__.py` — package surface
- **Use:** re-exports `VectorStore`, `VectorRecord`, `VectorSearchResult`,
  `MetadataFilter`, `ChromaVectorStore`, `sanitize_metadata`.
- **Why it's here:** retrieval imports from `app.vectorstore` (the abstraction),
  never the Chroma module path directly.
- **If missing:** those imports break.
- **What it contributes:** the dependency-inversion seam of the storage layer.

### `interface.py` — `VectorStore` ABC + data types
- **Use:** the storage contract: `ensure_collection`, `add`, `upsert`, `search`,
  `get_all`, `delete_by_where`; plus `VectorRecord` (id/vector/metadata),
  `VectorSearchResult` (id/score/text/metadata — **similarity, higher = better**),
  `MetadataFilter` (a validated dict wrapper).
- **Why it's here:** retrieval and indexing must not be coupled to Chroma's
  API; the ABC is what keeps them portable and testable against a fake.
- **If missing:** there is no storage contract — the whole retrieval layer would
  be welded to one vendor.
- **What it contributes:** the interface that encodes the project's storage
  semantics (similarity scores, sanitised metadata, where-filters).
- **How it works:** an ABC with typed signatures; `MetadataFilter` validates
  the dict shape used across search/chat.

### `chroma.py` — `ChromaVectorStore`
- **Use:** the ChromaDB implementation of the contract: local persistent client
  (or `EphemeralClient` when injected for tests), cosine space, dimension
  guard, sanitised metadata, and error translation into the domain hierarchy
  (`NotFoundError` / `ExternalServiceError` / `ValidationError`).
- **Why it's here:** the real storage engine of the app.
- **If missing:** semantic/hybrid/rerank retrieval and indexing have no store.
- **What it contributes:** durable vector storage with a clean contract, plus a
  hardened surface (chromadb's own exceptions are never allowed to leak).
- **How it works:** `ChromaVectorStore(settings, logger, *, client_factory=None)`
  — injectable factory (tests pass an isolated `EphemeralClient` with
  `allow_reset=True` + `client.reset()` to dodge the process-level singleton
  gotcha). Search unwraps Chroma's nested results and coerces numpy vectors
  with `float()`; metadata is sanitised (primitives only) and never empty
  (Chroma rejects `{}`); dimension mismatches raise a typed error before Chroma
  sees them.

### `utils.py` — store helpers
- **Use:** `sanitize_metadata` (drops non-primitive values so Chroma accepts the
  metadata) and `validate_dimension` (guards embedding dim mismatches early).
- **Why it's here:** these invariants are enforced by every add/upsert; one
  shared implementation beats scattered checks.
- **If missing:** invalid metadata or wrong-dimension vectors reach Chroma and
  surface as cryptic vendor errors.
- **What it contributes:** the correctness guardrails of the storage layer.
- **How it works:** pure functions, unit-tested through `test_vectorstore.py`.
