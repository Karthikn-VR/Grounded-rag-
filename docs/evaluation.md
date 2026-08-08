# Evaluation

The evaluation suite lives in `backend/app/evaluation/` and measures RAG quality
from ground-truth-labelled samples. It is fully deterministic and offline by
default; RAGAS is optional.

## Metrics (`metrics.py`)

Pure functions, no models, no network:

| Metric | Meaning | Default implementation |
| --- | --- | --- |
| `context_precision` | How much of the retrieved context is relevant, weighted to the top of the ranking (RAGAS-style). | `relevant_ids` at position `p` contributes `hits/p`. |
| `context_recall` | What fraction of the known-relevant chunks the retriever found. | `|relevant ∩ retrieved| / |relevant|`. |
| `faithfulness` | What fraction of the answer's claims are supported by the context it was grounded in. | Sentence-split claims; each claim is supported if ≥ 60% of its tokens appear in the context. |
| `answer_relevancy` | How similar the generated answer is to a reference answer. | Token Jaccard. |

`faithfulness` and `answer_relevancy` accept injectable `splitter` / `support` /
`similarity` callables, so a deployment can swap in an LLM or embedding judge
without changing call sites.

## RAGAS (`ragas_eval.py`)

RAGAS is an **allowed external library for metrics only** — never part of the
retrieval pipeline. It is an optional dependency: `RagasEvaluator` lazily
imports `ragas` on first use, and the import is routed through an injectable
runner factory so tests substitute a fake and CI never needs ragas installed.

Install ragas and run:

```python
from app.evaluation.ragas_eval import RagasEvaluator, RagasSample
from app.config.settings import Settings

report = RagasEvaluator(Settings(), logger).evaluate(
    [RagasSample(question="…", answer="…", contexts=[…], ground_truth="…")]
)
print(report.metric_scores)  # {"faithfulness": 0.9, …}
```

> Import paths and metric names shift across ragas releases — confirm them
> against the installed version if an upgrade breaks the integration.

## Benchmark (`benchmark.py`)

`BenchmarkRunner` runs the real pipeline over a labelled dataset: retrieve
context, generate an answer (via the configured LLM) or use pre-supplied
answers/contexts, then compute the four metrics per sample.

```python
from app.evaluation.benchmark import BenchmarkRunner, BenchmarkSample, save_report

report = await BenchmarkRunner(settings, logger).run(
    [BenchmarkSample(question="…", reference_answer="…", relevant_document_ids=[…])]
)
save_report(report, settings.benchmark_report_dir)
# writes benchmark-<timestamp>.json + .md (summary table + per-sample scores)
```

The JSON/Markdown report includes the config snapshot (retrieval mode, top-k,
model, context budget) so every run is reproducible.

## Running

```bash
cd backend
.venv/Scripts/python.exe -m pytest tests/test_evaluation.py -v   # 28 tests, offline
```

## Interpreting

- **Context precision** — a retriever that ranks relevant chunks first scores 1.0; it rewards *ordering*, not just recall.
- **Context recall** — coverage of the labelled relevant set; 1.0 means everything relevant was retrieved.
- **Faithfulness** — how grounded the answer is; a hallucinated claim that isn't in the context drops this.
- **Answer relevancy** — lexical proxy for answer quality; the strongest signal when you tune the prompt/LLM.
