# evaluation — RAG quality measurement

Measures how good the RAG system actually is, from ground-truth-labelled
samples. Three layers:

- `metrics.py` — deterministic, offline RAGAS-style metrics (no models/network)
- `ragas_eval.py` — optional RAGAS integration (lazy-imported, never required)
- `benchmark.py` — run the real pipeline over a dataset and write a report

RAGAS is an **allowed external library for metrics only** — never part of the
retrieval pipeline — and is optional: the wrapper raises `ExternalServiceError`
if ragas isn't installed, and CI/tests substitute a fake runner.

## Files

### `__init__.py` — package surface
- **Use:** re-exports the metric functions, dataclasses, and evaluators.
- **Why it's here:** one import line covers the whole evaluation API.
- **If missing:** `from app.evaluation import ...` fails.
- **What it contributes:** the public surface of the eval suite.

### `metrics.py` — the four core metrics
- **Use:** `context_precision` (relevant context ranked to the top), `context_recall`
  (fraction of relevant chunks retrieved), `faithfulness` (answer claims
  supported by context), `answer_relevancy` (answer ↔ reference similarity);
  plus helpers `split_sentences`, `token_overlap`, `jaccard_similarity`.
- **Why it's here:** these are the standard RAG quality axes, re-implemented as
  pure functions so they are deterministic, offline, and unit-testable —
  no LLM judge required for CI.
- **If missing:** there is no way to measure retrieval/answer quality; the
  benchmark has nothing to compute.
- **What it contributes:** the measurement foundation. `faithfulness` and
  `answer_relevancy` accept injectable `splitter` / `support` / `similarity`
  callables so a deployment can swap in an LLM or embedding judge without
  changing call sites.
- **How it works:** RAGAS-style formulations. Context precision is a
  position-weighted hits measure; recall is `|relevant ∩ retrieved|/|relevant|`;
  faithfulness sentence-splits the answer and checks token overlap against the
  context (threshold 0.6); relevancy uses token Jaccard by default.

### `ragas_eval.py` — `RagasEvaluator` (lazy RAGAS)
- **Use:** scores samples through the real ragas library when installed.
- **Why it's here:** the spec allows ragas for metrics, but it must stay out of
  the retrieval pipeline and out of CI unless explicitly installed.
- **If missing:** the optional ragas path disappears (the deterministic metrics
  still work).
- **What it contributes:** the "bring your own judge" escape hatch — use the
  canonical ragas implementations when you have them.
- **How it works:** `RagasEvaluator(settings, logger, *, runner_factory=None)`.
  `evaluate(samples)` routes through `_default_runner` (injectable) which
  lazy-imports ragas' modern `EvaluationDataset`/`SingleTurnSample` API on first
  use. Not installed → `ExternalServiceError("ragas is not installed")`, which
  tests assert via a monkeypatched `__import__`.

### `benchmark.py` — `BenchmarkRunner` + reports
- **Use:** runs retrieval + (optionally) answer generation over a labelled
  dataset, computes the four metrics per sample, and produces a reproducible
  report.
- **Why it's here:** metrics are only useful on real inputs; this is the harness
  that turns a dataset into a scorecard.
- **If missing:** no way to run an evaluation pass or write a report.
- **What it contributes:** `BenchmarkReport` with `.summary()` /
  `.to_markdown()`; `save_report` writes timestamped `.json` + `.md` to
  `settings.benchmark_report_dir` (default `./data/evaluation`) including the
  config snapshot (mode, top-k, model, context budget) so every run is
  reproducible.
- **How it works:** `BenchmarkRunner(settings, logger, *, retriever=None,
  answer_generator=None)` — async `run(samples)`; injectable `retriever` and an
  answer generator (default `_PipelineAnswerGenerator` builds the real prompt
  and calls the real LLM; tests inject a deterministic stub).
