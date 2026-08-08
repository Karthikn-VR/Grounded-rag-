# ingestion/loaders — per-format document readers

One loader per supported format, each producing the same structured
`LoaderResult` (text + headings + page breaks) so the rest of the pipeline is
format-agnostic. The extension→loader map in `__init__.py` is the single source
of truth for what the system can ingest: **PDF, Markdown, TXT, DOCX**.

Hand-rolled, no LangChain document loaders: PDF is read with `pypdf`, DOCX with
`python-docx`, Markdown/TXT with stdlib — each chosen because it is the
minimal, battle-tested tool for that one format.

## Files

### `__init__.py` — loader registry
- **Use:** the `_EXTENSION_LOADERS` map (`.pdf`→`PdfLoader`, `.md`/`.markdown`→
  `MarkdownLoader`, `.txt`→`TxtLoader`, `.docx`→`DocxLoader`) and
  `get_loader(extension)`, plus `SUPPORTED_EXTENSIONS`.
- **Why it's here:** new formats are one map entry away; unknown formats raise
  `UnsupportedFormatError` with the supported list.
- **If missing:** nothing can dispatch a file to its reader; the upload route's
  extension check has no source of truth.
- **What it contributes:** the registry that both the pipeline and the upload
  validation depend on.
- **How it works:** `get_loader` normalises `"pdf"`/`".pdf"`/`"PDF"` and looks up
  the map, raising a descriptive error on miss.

### `base.py` — `DocumentLoader`, `LoaderResult`, `RawHeading`, `decode_text`
- **Use:** the loader contract every format implements, the shared result type,
  and byte-decoding helpers.
- **Why it's here:** a common contract is what lets the pipeline treat all
  formats uniformly.
- **If missing:** loaders have no shared shape; the pipeline can't be
  format-agnostic.
- **What it contributes:** the interface + result model of the ingestion front
  end (`LoaderResult.load_document(filename, data) -> list[ParsedDocument]`).
- **How it works:** `DocumentLoader` is an ABC with a `load_document` method;
  `decode_text` sniffs/falls back across encodings for bytes input.

### `pdf_loader.py` — `PdfLoader` (via `pypdf`)
- **Use:** extracts text and page boundaries from PDF files.
- **Why it's here:** PDFs are the most common document format and the hardest
  (no reliable DOM); `pypdf` is the minimal well-tested extractor.
- **If missing:** `.pdf` uploads raise `UnsupportedFormatError`.
- **What it contributes:** page-aware PDF ingestion — text per page, page breaks
  recorded so chunks carry correct page numbers.
- **How it works:** iterates `PdfReader.pages`, extracts text per page, handles
  empty/odd pages, and assembles a `LoaderResult` with page markers.

### `docx_loader.py` — `DocxLoader` (via `python-docx`)
- **Use:** extracts paragraphs and heading structure from `.docx` files.
- **Why it's here:** DOCX is XML-based; `python-docx` maps that to a clean
  paragraph API without reimplementing OOXML.
- **If missing:** `.docx` uploads are unsupported.
- **What it contributes:** heading-aware DOCX ingestion — paragraph styles are
  read as heading levels so chunking can keep sections together.
- **How it works:** walks `document.paragraphs`, maps style names to heading
  levels, emits `RawHeading`s + text.

### `markdown_loader.py` — `MarkdownLoader` (stdlib)
- **Use:** parses Markdown text into headings + body.
- **Why it's here:** Markdown needs no parser dependency — a line-based scan of
  `#`-prefixed headings is enough and keeps the dependency surface minimal.
- **If missing:** `.md`/`.markdown` uploads are unsupported.
- **What it contributes:** heading-aware Markdown ingestion (headings → sections).
- **How it works:** a small state machine over lines: heading regex `^#{1,6}\s+`,
  everything else accumulates as body text.

### `txt_loader.py` — `TxtLoader` (stdlib)
- **Use:** reads plain text files (with encoding fallback via `decode_text`).
- **Why it's here:** the simplest format — no structure beyond lines.
- **If missing:** `.txt` uploads are unsupported.
- **What it contributes:** the guaranteed-to-work baseline format for quick
  testing and ingestion.
- **How it works:** decodes bytes, splits lines, emits one body text block.
