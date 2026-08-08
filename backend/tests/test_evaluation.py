"""Phase 18 — evaluation metrics, RAGAS wrapper, and benchmark tests.

Deterministic and offline: the metrics are pure functions, the RAGAS evaluator
uses an injectable runner factory (ragas is never imported), and the benchmark
runs against a fake retriever + async answer generator. No network, no models.
"""

from __future__ import annotations

import builtins
import json

import pytest
import structlog

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, ValidationError
from app.evaluation.benchmark import (
    BenchmarkReport,
    BenchmarkResult,
    BenchmarkRunner,
    BenchmarkSample,
    save_report,
)
from app.evaluation.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
    jaccard_similarity,
    split_sentences,
    token_overlap,
)
from app.evaluation.ragas_eval import RagasEvaluator, RagasReport, RagasSample
from app.vectorstore import VectorSearchResult


def _logger() -> structlog.typing.FilteringBoundLogger:
    return structlog.get_logger("test_evaluation")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _chunk(chunk_id: str, text: str) -> VectorSearchResult:
    return VectorSearchResult(id=chunk_id, score=0.9, text=text, metadata={})


class _FakeRetriever:
    def __init__(self, chunks: list[VectorSearchResult]) -> None:
        self.chunks = chunks

    def search(self, query: str, *, top_k=None, collection=None, where=None) -> list[VectorSearchResult]:
        return list(self.chunks)


async def _fake_answer(question: str, contexts: list[str]) -> str:
    return "Alpha explains the setup."


# --------------------------------------------------------------------------- #
# Context metrics
# --------------------------------------------------------------------------- #
def test_context_precision_rewards_top_ranking() -> None:
    # c0 relevant and first -> precision 1.0
    result = context_precision(["c0", "c1", "c2"], ["c0"])
    assert result.score == pytest.approx(1.0)
    # same relevant set but ranked last -> strictly worse
    result_late = context_precision(["c1", "c2", "c0"], ["c0"])
    assert result_late.score == pytest.approx(1.0 / 3)
    assert result_late.score < result.score


def test_context_precision_multiple_relevant() -> None:
    # relevant at positions 1 and 2: (1/1 + 2/2) / 2 = 1.0
    result = context_precision(["c0", "c1", "c2"], ["c0", "c1"])
    assert result.score == pytest.approx(1.0)


def test_context_precision_no_hits_is_zero() -> None:
    result = context_precision(["c3", "c4"], ["c0", "c1"])
    assert result.score == 0.0
    assert result.details["relevant_retrieved"] == 0


def test_context_precision_empty_inputs_are_zero() -> None:
    assert context_precision([], ["c0"]).score == 0.0
    assert context_precision(["c0"], []).score == 0.0


def test_context_recall_fraction_of_relevant_found() -> None:
    result = context_recall(["c0", "c1"], ["c0", "c1", "c2"])
    assert result.score == pytest.approx(2 / 3)
    assert result.details == {"relevant_total": 3, "relevant_retrieved": 2}


def test_context_recall_full_and_none() -> None:
    assert context_recall(["c0", "c1"], ["c0", "c1"]).score == pytest.approx(1.0)
    assert context_recall(["c5"], ["c0", "c1"]).score == pytest.approx(0.0)


def test_context_recall_no_relevant_labelled_is_zero() -> None:
    result = context_recall(["c0"], [])
    assert result.score == 0.0
    assert result.details["note"] == "no_relevant_labelled"


# --------------------------------------------------------------------------- #
# Faithfulness
# --------------------------------------------------------------------------- #
def test_faithfulness_all_claims_supported() -> None:
    result = faithfulness("Alpha explains the setup.", "Alpha explains the setup.")
    assert result.score == pytest.approx(1.0)
    assert result.details["claims_total"] == 1


def test_faithfulness_partially_supported() -> None:
    answer = "Alpha explains the setup. The ocean is blue."
    context = "Alpha explains the setup."
    result = faithfulness(answer, context)
    assert result.score == pytest.approx(0.5)
    assert result.details == {"claims_total": 2, "claims_supported": 1}


def test_faithfulness_empty_answer_scores_zero() -> None:
    result = faithfulness("", "any context")
    assert result.score == 0.0
    assert result.details["reason"] == "empty_answer"


def test_faithfulness_injectable_scorers() -> None:
    always = faithfulness("The ocean is blue.", "Alpha explains the setup.", support=lambda claim, ctx: 1.0)
    assert always.score == pytest.approx(1.0)
    never = faithfulness("The ocean is blue.", "Alpha explains the setup.", support=lambda claim, ctx: 0.0)
    assert never.score == pytest.approx(0.0)


def test_split_sentences() -> None:
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("   ") == []
    assert split_sentences("") == []


def test_token_overlap_bounds() -> None:
    assert token_overlap("alpha beta", "alpha beta gamma") == pytest.approx(1.0)
    assert token_overlap("alpha beta", "gamma delta") == pytest.approx(0.0)
    assert token_overlap("", "anything") == 1.0


# --------------------------------------------------------------------------- #
# Answer relevancy
# --------------------------------------------------------------------------- #
def test_answer_relevancy_exact_and_partial() -> None:
    assert answer_relevancy("alpha beta", "alpha beta").score == pytest.approx(1.0)
    assert answer_relevancy("alpha beta", "alpha gamma").score == pytest.approx(1 / 3)


def test_answer_relevancy_empty_is_zero() -> None:
    assert answer_relevancy("", "alpha").score == pytest.approx(0.0)


def test_answer_relevancy_injectable_similarity() -> None:
    result = answer_relevancy("anything", "anything", similarity=lambda a, b: 0.42)
    assert result.score == pytest.approx(0.42)


def test_jaccard_similarity() -> None:
    assert jaccard_similarity("a b", "b c") == pytest.approx(1 / 3)


# --------------------------------------------------------------------------- #
# RAGAS wrapper
# --------------------------------------------------------------------------- #
def _ragas_runner_factory(captured: dict):
    def factory():
        def run(samples: list[RagasSample], metrics: list[str]) -> dict[str, float]:
            captured["metrics"] = list(metrics)
            return {"faithfulness": 0.8, "answer_relevancy": 0.7}
        return run
    return factory


def test_ragas_evaluate_aggregates_scores() -> None:
    captured: dict = {}
    evaluator = RagasEvaluator(Settings(), _logger(), runner_factory=_ragas_runner_factory(captured))
    samples = [
        RagasSample(question="q1", answer="a1", contexts=["c"], ground_truth="g"),
        RagasSample(question="q2", answer="a2", contexts=["c"], ground_truth="g"),
    ]
    report = evaluator.evaluate(samples, metrics=["faithfulness", "answer_relevancy"])
    assert isinstance(report, RagasReport)
    assert report.sample_count == 2
    assert report.metric_scores == {"faithfulness": 0.8, "answer_relevancy": 0.7}
    assert captured["metrics"] == ["faithfulness", "answer_relevancy"]


def test_ragas_evaluate_uses_default_metrics_when_omitted() -> None:
    captured: dict = {}
    evaluator = RagasEvaluator(Settings(), _logger(), runner_factory=_ragas_runner_factory(captured))
    evaluator.evaluate([RagasSample(question="q", answer="a", contexts=["c"])])
    assert captured["metrics"] == [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]


def test_ragas_evaluate_rejects_empty_samples() -> None:
    evaluator = RagasEvaluator(Settings(), _logger(), runner_factory=_ragas_runner_factory({}))
    with pytest.raises(ValidationError):
        evaluator.evaluate([])


def test_default_runner_raises_when_ragas_missing(monkeypatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ragas" or name.startswith("ragas."):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    evaluator = RagasEvaluator(Settings(), _logger())
    with pytest.raises(ExternalServiceError) as exc_info:
        evaluator.evaluate([RagasSample(question="q", answer="a", contexts=["c"])])
    assert "ragas is not installed" in str(exc_info.value)


# --------------------------------------------------------------------------- #
# Benchmark runner
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_benchmark_run_computes_metrics() -> None:
    runner = BenchmarkRunner(
        Settings(),
        _logger(),
        retriever=_FakeRetriever(
            [_chunk("c0", "Alpha explains the setup."), _chunk("c1", "Beta covers configuration.")]
        ),
        answer_generator=_fake_answer,
    )
    samples = [
        BenchmarkSample(
            question="What is the setup?",
            reference_answer="Alpha explains the setup.",
            relevant_document_ids=["c0"],
        )
    ]
    report = await runner.run(samples)
    assert len(report.results) == 1
    result = report.results[0]
    assert result.context_precision == pytest.approx(1.0)
    assert result.context_recall == pytest.approx(1.0)
    assert result.faithfulness == pytest.approx(1.0)
    assert result.answer_relevancy == pytest.approx(1.0)
    assert result.answer_generated is True
    assert result.retrieved_count == 2


@pytest.mark.asyncio
async def test_benchmark_uses_supplied_answer_and_context() -> None:
    called: list[str] = []

    async def generator(question: str, contexts: list[str]) -> str:
        called.append(question)
        return "unused"

    runner = BenchmarkRunner(
        Settings(),
        _logger(),
        retriever=_FakeRetriever([]),
        answer_generator=generator,
    )
    samples = [
        BenchmarkSample(
            question="q",
            reference_answer="golden answer",
            relevant_document_ids=["c0"],
            answer="Alpha explains the setup.",
            context="Alpha explains the setup.",
        )
    ]
    report = await runner.run(samples)
    result = report.results[0]
    assert result.answer_generated is False
    assert called == []  # generator never invoked
    assert result.faithfulness == pytest.approx(1.0)
    assert result.answer_relevancy == pytest.approx(0.0)  # no token overlap with reference


@pytest.mark.asyncio
async def test_benchmark_rejects_empty_samples() -> None:
    runner = BenchmarkRunner(Settings(), _logger(), retriever=_FakeRetriever([]), answer_generator=_fake_answer)
    with pytest.raises(ValidationError):
        await runner.run([])


@pytest.mark.asyncio
async def test_benchmark_report_summary_means() -> None:
    runner = BenchmarkRunner(
        Settings(retrieval_mode="hybrid"),
        _logger(),
        retriever=_FakeRetriever([_chunk("c0", "Alpha explains the setup.")]),
        answer_generator=_fake_answer,
    )
    samples = [
        BenchmarkSample(question="q1", reference_answer="Alpha explains the setup.", relevant_document_ids=["c0"]),
        BenchmarkSample(question="q2", reference_answer="Alpha explains the setup.", relevant_document_ids=["c0"]),
    ]
    report = await runner.run(samples)
    summary = report.summary()
    assert summary["context_precision"] == pytest.approx(1.0)
    assert summary["context_recall"] == pytest.approx(1.0)
    assert summary["faithfulness"] == pytest.approx(1.0)
    assert report.config["retrieval_mode"] == "hybrid"


# --------------------------------------------------------------------------- #
# Report serialization
# --------------------------------------------------------------------------- #
def _report() -> BenchmarkReport:
    result = BenchmarkResult(
        sample_index=0,
        question="What is alpha?",
        context_precision=1.0,
        context_recall=0.5,
        faithfulness=0.8,
        answer_relevancy=0.9,
    )
    return BenchmarkReport(
        generated_at="2026-08-08T10:00:00+00:00",
        config={"retrieval_mode": "hybrid", "default_top_k": 5},
        results=[result],
    )


def test_report_summary_empty_results_is_zero() -> None:
    report = BenchmarkReport(generated_at="now", config={}, results=[])
    assert report.summary() == {
        "context_precision": 0.0,
        "context_recall": 0.0,
        "faithfulness": 0.0,
        "answer_relevancy": 0.0,
    }


def test_report_to_markdown() -> None:
    md = _report().to_markdown()
    assert md.startswith("# RAG Benchmark Report")
    assert "| Metric | Mean |" in md
    assert "What is alpha?" in md
    assert "| 0 |" in md


def test_save_report_writes_json_and_markdown(tmp_path) -> None:
    json_path, md_path = save_report(_report(), tmp_path)
    assert json_path.exists() and json_path.name.startswith("benchmark-")
    assert md_path.exists() and md_path.name.endswith(".md")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["config"]["retrieval_mode"] == "hybrid"
    assert payload["summary"]["context_precision"] == pytest.approx(1.0)
    assert payload["results"][0]["question"] == "What is alpha?"
    assert md_path.read_text(encoding="utf-8").startswith("# RAG Benchmark Report")
