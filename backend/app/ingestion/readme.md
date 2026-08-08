# ingestion — document ingestion, chunking, indexing

Turns raw files into searchable chunks. The pipeline is deliberately
**hand-rolled, no LangChain**: each format has its own loader, a cleaner
normalises text, the parser extracts pages + headings, metadata is captured,
and the chunker splits into retrieval units that carry `page` + `section`
metadata. `indexing.py` orchestrates the whole flow (upload → parse → chunk →
embed → store) and manages document lifecycle.

## Files

### `__init__.py` — package surface
- **Use:** re-exports `Chunker`, `IngestionPipeline`, `MetadataExtractor`,
  `TextCleaner`, `TextParser`.
- **Why it's here:** stable public surface for the ingestion layer.
- **If missing:** `from app.ingestion import ...` breaks.
- **What it contributes:** one import line for the pipeline components.

### `loaders/` — per-format readers
See `loaders/readme.md`. One loader per supported format (PDF, DOCX, Markdown,
TXT), registered by extension in `loaders/__init__.py`.

### `cleaner.py` — `TextCleaner`
- **Use:** normalises extracted text (whitespace, control characters, encoding
  artefacts) before parsing/chunking.
- **Why it's here:** raw loader output is messy (double spaces, stray bytes,
  PDF spacing quirks); downstream chunking and embedding are sensitive to it.
- **If missing:** chunks and embeddings inherit dirty text — poorer retrieval
  and noisier output.
- **What it contributes:** consistent text quality at the very front of the
  pipeline.
- **How it works:** pure string transforms applied over a paragraph list.

### `parser.py` — `TextParser`, `ParsedDocument`, `page_bounds`, `page_for_offset`
- **Use:** builds the structured view of a document: text plus `Heading`s and
  `DocumentPage`s with character offsets, and maps an offset → page.
- **Why it's here:** retrieval needs to answer "which page/section did this
  chunk come from" — that attribution originates here.
- **If missing:** chunks have no page/section context → filters, citations, and
  source labels in the UI all break.
- **What it contributes:** the document model (`ParsedDocument`) that loaders
  produce and the chunker consumes, plus the offset→page mapping used to tag
  chunks.
- **How it works:** consumes a loader's `LoaderResult` (raw text, headings,
  page breaks) and assembles a flat text buffer with recorded offsets.

### `metadata.py` — `MetadataExtractor`
- **Use:** derives document metadata (title, author, date, source) from the
  parsed document.
- **Why it's here:** documents carry facts beyond their body text; those become
  filterable/storable metadata.
- **If missing:** metadata fields are absent — no title/source on summaries and
  no metadata to filter by.
- **What it contributes:** richer, more useful document records.
- **How it works:** inspects headings/paragraphs for structured fields and
  exposes them on `DocumentMetadata`.

### `chunker.py` — `Chunker`
- **Use:** splits a parsed document into `Chunk`s — heading-aware (sections
  stay together), page-aware (page boundaries respected), with recursive
  splitting for long text and configurable overlap.
- **Why it's here:** chunks are **the unit of retrieval**; their size/boundaries
  directly drive retrieval quality and how citations read.
- **If missing:** nothing to embed/store — the whole index is empty.
- **What it contributes:** the retrieval units, each carrying `page` +
  `section` metadata that the vector store preserves and later phases filter
  and cite.
- **How it works:** walks sections in document order, merges up to
  `chunk_size` tokens while keeping headings attached, splits oversized
  segments recursively at sentence/word boundaries, and stamps every chunk with
  its page + heading path.

### `pipeline.py` — `IngestionPipeline`
- **Use:** the composition root of ingestion: loader → cleaner → parser →
  metadata → chunker.
- **Why it's here:** one call should turn bytes into chunks regardless of
  format.
- **If missing:** callers would have to wire the 5 stages themselves.
- **What it contributes:** the single public ingestion path
  (`IngestionPipeline.ingest(filename, data) -> Document`), used by indexing.
- **How it works:** DI-style, receives the settings + logger and internally
  instantiates the stages; selects the loader via the registry, then pipes the
  result through the stages.

### `indexing.py` — `IndexingService` (+ `UploadReceipt`)
- **Use:** orchestrates the live path: `prepare_upload` (validate + persist to
  `data/uploads`), `index_receipt` (ingest the saved bytes with the **original
  filename** so `source_name` stays meaningful), `list_documents` (distinct ids
  from the vector store), `delete_document` (chunks by `where` filter + upload
  file).
- **Why it's here:** ingestion must be *driven* — by the API, by a background
  task, or by a test — and lifecycle operations (list/delete) need a home.
- **If missing:** the upload route has nothing to call; documents can never be
  indexed or removed.
- **What it contributes:** the transactional glue between the HTTP layer and
  the pipeline + vector store, and the document lifecycle API the frontend
  Documents page uses.
- **How it works:** `IndexingService(settings, logger, *, embedder=None,
  vector_store=None, pipeline=None)` — injectable so tests plug in a fake
  embedder and an ephemeral store. The `_index` step runs
  pipeline → chunk → embed → store in one flow.
