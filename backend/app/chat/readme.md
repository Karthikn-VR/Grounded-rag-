# chat — guardrails, citations, memory, and orchestration

The conversational layer. Four single-responsibility pieces:

1. `guardrails.py` — block prompt injection / unsafe content
2. `citation.py` — turn `[n]` markers in the answer into structured citations
3. `memory.py` — persist sessions + messages in SQLite
4. `service.py` — orchestrate the full RAG turn

`ChatService` composes 1–3 plus retrieval and the LLM into one loop. Nothing in
this package knows about HTTP — it is pure service logic, driven by the `api/`
routes.

## Files

### `__init__.py` — package surface
- **Use:** re-exports `ChatMemory`, `ChatService`, `Guardrails`,
  `extract_citations`.
- **Why it's here:** one import line for the whole chat layer.
- **If missing:** `from app.chat import ...` fails.
- **What it contributes:** a stable public surface.

### `guardrails.py` — `Guardrails` + `GuardrailVerdict`
- **Use:** input checks (prompt-injection patterns, jailbreak heuristics,
  disallowed instructions, length caps) and output checks (refusal patterns,
  PII — email/phone/SSN, forbidden topics, length caps).
- **Why it's here:** an LLM-backed chat endpoint is the classic attack surface
  for prompt injection. Guarding at both input (before the LLM spends money /
  touches the index) and output (before the user sees something unsafe) is the
  defence-in-depth the spec demands.
- **If missing:** a crafted query could smuggle instructions into the index or
  the prompt; a leaked SSN could reach the user. The `/search` and `/chat`
  routes call `check_input` explicitly, so removal also breaks those routes'
  guard paths.
- **What it contributes:** a deterministic, table-driven safety layer that is
  trivially testable (30 tests) and configurable via injectable regex patterns.
- **How it works:** pure functions over compiled regex tables. `check_input`
  / `check_output` return `GuardrailVerdict(allowed, reasons)`; a blocked
  verdict becomes a `GuardrailError` in the API layer. No ML, no network — it
  can never be flaky.

### `citation.py` — `extract_citations`
- **Use:** parses `[n]` markers out of the LLM answer and maps them to the
  chunks that were actually packed into the prompt.
- **Why it's here:** grounded answers need auditable sources; the prompt
  instructs the model to cite `[1]`, `[2]`, … and this function closes the loop.
- **If missing:** answers would contain raw `[1]` tokens with no structured
  citations — the core RAG value (verifiability) is lost.
- **What it contributes:** the citation list that drives the UI (snippet,
  document, page, section) and the audit trail for faithfulness.
- **How it works:** regex-scans the answer for `[n]`; maps to `chunks[n-1]`
  (prompt-relative indexing — `Prompt.packed_chunks` records only the chunks
  actually sent); dedupes; ignores out-of-range markers; builds a ≤240-char
  snippet with an ellipsis. Pure function — unit-testable.

### `memory.py` — `ChatMemory`
- **Use:** session create/get/list/delete and message add/get, with
  chronological history windowing (newest `limit`).
- **Why it's here:** multi-turn chat needs durable state; the spec chose
  stdlib SQLite (no ORM) for this.
- **If missing:** conversations are stateless — passing a `session_id` would
  do nothing and context would never persist.
- **What it contributes:** the persistence half of multi-turn memory. It is the
  only place that maps rows → chat objects; it records *turns*, while the
  vector store remains the source of truth for document chunks.
- **How it works:** takes a `Database` (one persistent SQLite connection) and
  issues parameterised SQL with per-op `with conn:` transactions. Raises
  `NotFoundError` on missing sessions, `ValidationError` on bad roles.

### `service.py` — `ChatService`
- **Use:** the multi-turn RAG orchestration loop.
- **Why it's here:** the heart of the product. Kept as one coherent module so
  the request lifecycle (below) is reviewable end to end.
- **If missing:** the `/chat` and `/chat/stream` routes have nothing to call —
  the product stops being a RAG system.
- **What it contributes:** the composition of every other service into a
  grounded, guarded, citable, persistent conversation.
- **How it works:** `answer()` (and streaming `answer_stream()`) runs:
  1. input guardrail (blocked → `GuardrailError`)
  2. resolve or create the session
  3. load recent history (`chat_history_turns`)
  4. retrieve via `Retriever` (hybrid/rerank per config)
  5. pack the context budget with `PromptBuilder`
  6. call the LLM (streaming emits `session`/`delta`/`done` events)
  7. output guardrail
  8. extract citations (mapped only to chunks actually in the prompt)
  9. persist both turns
  All services are injected (DI-style) so tests drive it with fakes end to end.
