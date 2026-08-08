# Retrieval

`RETRIEVAL_MODE` selects the strategy: `semantic` | `bm25` | `hybrid` | `rerank`.
The `Retriever` facade owns collection-name and `where`-filter plumbing and
delegates to the mode's implementation.

All strategies return `VectorSearchResult(id, score, text, metadata)` with
`score` = **similarity** (higher is better), so callers never see
backend-specific distance semantics.

## Semantic (`semantic`)

`app/retrieval/semantic.py` — embed the query with `EmbeddingService`, then
cosine-search ChromaDB. Metadata filters (`{"document_id": …}`, `{"page": {"$gt": 2}}`,
`$and`/`$or`) narrow results exactly as stored.

## BM25 (`bm25`)

`app/retrieval/bm25.py` — a hand-rolled Okapi BM25 index over the chunk texts of
a collection (tokenized with a small word tokenizer, `k1=1.5`, `b=0.75`). The
index is rebuilt per query — O(n) and fine for a portfolio; the trade-off is
documented in the module. Scores are normalized to the similarity shape so
hybrid fusion can treat both backends uniformly. This catches exact terms,
acronyms, and IDs that a vector search can miss.

## Hybrid (`hybrid`)

`app/retrieval/hybrid.py` — runs semantic **and** BM25, fusing with Reciprocal
Rank Fusion:

```
score(d) = Σ over backends of  1 / (k + rank(d))   with k = 60
```

Each backend fetches `HYBRID_CANDIDATES` (default 20) before fusing, then the
fused list is trimmed to `top_k`. The fused ordering beats either backend alone
on fixtures where one strategy ranks the right document low.

## Rerank (`rerank`)

`app/retrieval/reranker.py` — the precision stage on top of hybrid retrieval. A
cross-encoder (`BAAI/bge-reranker-base` by default, configurable) scores
`(query, candidate)` pairs in one batched predict call and re-sorts. The model
loads lazily via an injectable factory, mirroring `EmbeddingService` exactly.

## Chunks are the unit of retrieval

Every `Chunk` carries `page` + `section` metadata. These are preserved into
vector-store metadata so filters (`where`), citations, and the UI's source
labels can all attribute content precisely. See
[`docs/evaluation.md`](evaluation.md) for how retrieval quality is measured.
