# retrieval — semantic, BM25, hybrid (RRF), rerank

The retrieval stack. A `Retriever` facade selects a strategy from
`settings.retrieval_mode` (`semantic` | `bm25` | `hybrid` | `rerank`) and owns
the collection-name + filter plumbing; each strategy returns
`VectorSearchResult(id, score, text, metadata)` with **similarity semantics
(higher = better)**, so callers never see backend-specific distance details.

The design is layered: semantic and BM25 are peers; hybrid fuses them with
Reciprocal Rank Fusion; rerank is a precision stage on top of hybrid. Any mode
can be selected at runtime — a portfolio strength.

## Files

### `__init__.py` — package surface
- **Use:** re-exports `Retriever`, the four strategies, `Reranker`.
- **Why it's here:** stable public surface.
- **If missing:** `from app.retrieval import ...` breaks.

### `retriever.py` — `Retriever` facade (+ `RetrievalStrategy` protocol)
- **Use:** the single entry point: registers strategies by mode and dispatches
  `search(query, top_k, collection, where)` to the right one.
- **Why it's here:** callers (search/chat routes, benchmark) shouldn't know or
  care which strategy is active; mode is pure configuration.
- **If missing:** every caller would have to branch on the mode itself — logic
  leaks out of the retrieval layer.
- **What it contributes:** strategy selection, shared arg validation, and a
  stable `search()` signature for the whole app.
- **How it works:** a `RetrievalStrategy` protocol + a registered map; an
  unknown mode raises `ValidationError` listing the available modes.

### `semantic.py` — `SemanticRetriever`
- **Use:** embed the query, cosine-search the vector store.
- **Why it's here:** the meaning-aware baseline of the stack.
- **If missing:** the `semantic` and (indirectly) `hybrid`/`rerank` modes fail.
- **What it contributes:** ranked results for paraphrases/synonyms that
  keyword search misses.
- **How it works:** `SemanticRetriever(settings, logger, embedder, store)` —
  embeds via `EmbeddingService`, searches with default top-k + collection
  plumbing, logs `semantic_search`.

### `bm25.py` — `BM25Retriever` (+ `_BM25Index`)
- **Use:** exact-term keyword retrieval via a **hand-rolled Okapi BM25** index
  (`k1`/`b` from settings), a `[a-z0-9]+` tokenizer and a small stopword set.
- **Why it's here:** vector search misses exact terms, acronyms, and IDs; BM25
  catches them and is the classic lexical complement. Hand-rolled per the
  no-framework rule — the formula is a dozen lines.
- **If missing:** the `bm25` and `hybrid`/`rerank` modes lose their lexical arm.
- **What it contributes:** the keyword dimension of the hybrid fusion.
- **How it works:** rebuilds the index from the corpus on every search
  (O(n) — fine for a portfolio, documented trade-off) and returns only
  `score > 0` hits, normalised to similarity shape so fusion can treat both
  backends uniformly.

### `hybrid.py` — `HybridRetriever` + pure `fuse()`
- **Use:** runs semantic **and** BM25, fusing with Reciprocal Rank Fusion:
  `score(d) = Σ_backends 1/(k + rank(d))` (k = `rrf_k`, default 60).
- **Why it's here:** one strategy alone can rank the right document low;
  RRF's rank-based fusion needs no score calibration between heterogeneous
  backends — the strongest reason to hybridise.
- **If missing:** there is no fusion layer; `rerank` (which builds on hybrid)
  also breaks.
- **What it contributes:** the best-of-both ranking that neither backend
  produces alone, plus a **pure, unit-tested `fuse()`** (dedupe, deterministic
  id tie-break, 6-decimal rounding).
- **How it works:** fetches `hybrid_candidates` (default 20) from each backend,
  fuses by reciprocal rank, trims to `top_k`.

### `reranker.py` — `Reranker` + `RerankRetriever`
- **Use:** a cross-encoder (`BAAI/bge-reranker-base` by default) scores
  `(query, candidate)` pairs in one batched predict call and re-sorts.
- **Why it's here:** bi-encoder cosine similarity is coarse; the cross-encoder
  attends to query+candidate jointly and is the precision stage on top of
  hybrid. It mirrors `EmbeddingService` exactly — lazy load via injectable
  factory, `ExternalServiceError` on failure — so tests use a fake and torch is
  never needed in CI.
- **If missing:** the `rerank` mode disappears; top-k quality drops to
  hybrid-only.
- **What it contributes:** the final precision boost (and the demonstration that
  a model-backed stage can be added with zero pipeline changes).
- **How it works:** `RerankRetriever` = hybrid(candidates) → `Reranker.predict`
  (batched, `reranker_batch_size`) → re-sort → trim to `top_k`; id tie-break.

### `utils.py` — shared retrieval helpers
- **Use:** `validate_search_args` (query + top_k validation shared by all
  strategies) and `matches_filter` (evaluates Chroma-style `where` clauses —
  `$and`/`$or`, `$gt`/`$lt`/`$eq`/… — over a metadata dict).
- **Why it's here:** identical validation/filter logic across strategies would
  otherwise be duplicated three times.
- **If missing:** each retriever re-implements validation and filtering — drift
  risk and duplicated tests.
- **What it contributes:** one correct implementation of arg validation and
  where-clause matching.
- **How it works:** pure functions, table-driven operator dispatch, unit-tested
  through the retrieval suite.
