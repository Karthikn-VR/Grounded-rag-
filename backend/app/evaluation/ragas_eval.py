"""RAGAS evaluation wrapper.

RAGAS is an allowed external library *for metrics only* — it is never part of
the retrieval pipeline. It is also an optional dependency: importing this module
touches nothing, and :class:`RagasEvaluator` lazily imports ragas on first use.
The import is routed through an injectable runner factory so tests substitute a
fake and CI never requires ragas to be installed.

The default runner targets the modern ragas API (``EvaluationDataset`` +
``SingleTurnSample``). Import paths and metric names do shift across ragas
releases, so confirm them against the installed version if an upgrade breaks
the integration.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import structlog

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, ValidationError

__all__ = ["RagasEvaluator", "RagasReport", "RagasSample"]

# Metric keys are stable across the wrapper; the default runner maps them to
# whatever metric objects the installed ragas exposes.
DEFAULT_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

_Runner = Callable[[list["RagasSample"], list[str]], dict[str, float]]


@dataclass(frozen=True)
class RagasSample:
    """One labelled sample for RAGAS evaluation."""

    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    ground_truth: str = ""


@dataclass(frozen=True)
class RagasReport:
    """Aggregate RAGAS scores for a run."""

    metric_scores: dict[str, float]
    sample_count: int = 0
    details: dict[str, Any] = field(default_factory=dict)


class RagasEvaluator:
    """Runs RAGAS metrics over labelled samples (lazy ragas import)."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        runner_factory: Callable[[], _Runner] | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._runner_factory = runner_factory or (
            lambda: _default_runner(self._settings, self._logger)
        )

    def evaluate(
        self,
        samples: Sequence[RagasSample],
        *,
        metrics: Sequence[str] | None = None,
    ) -> RagasReport:
        """Run the requested RAGAS metrics over ``samples`` and aggregate them."""
        if not samples:
            raise ValidationError(detail="At least one evaluation sample is required.")
        names = list(metrics or DEFAULT_METRICS)
        runner = self._runner_factory()
        scores = runner(list(samples), names)
        self._logger.info(
            "ragas_evaluation_completed",
            samples=len(samples),
            metrics=names,
        )
        return RagasReport(metric_scores=scores, sample_count=len(samples))


def _default_runner(
    settings: Settings,
    logger: structlog.typing.FilteringBoundLogger,
) -> _Runner:
    """Build the ragas-backed runner, importing ragas lazily on first call."""

    def run(samples: list[RagasSample], metrics: list[str]) -> dict[str, float]:
        try:
            from ragas import (  # noqa: PLC0415 - lazy optional dep
                EvaluationDataset,
                SingleTurnSample,
                evaluate,
            )
            from ragas.metrics import (  # noqa: PLC0415 - lazy optional dep
                ContextPrecision,
                ContextRecall,
                Faithfulness,
                ResponseRelevancy,
            )
        except ImportError as exc:
            raise ExternalServiceError(
                detail="ragas is not installed. Install it to run RAGAS evaluation."
            ) from exc

        metric_map = {
            "faithfulness": Faithfulness(),
            "answer_relevancy": ResponseRelevancy(),
            "context_precision": ContextPrecision(),
            "context_recall": ContextRecall(),
        }
        selected = [metric_map[name] for name in metrics if name in metric_map]
        dataset = EvaluationDataset(
            samples=[
                SingleTurnSample(
                    user_input=sample.question,
                    response=sample.answer,
                    retrieved_contexts=list(sample.contexts),
                    reference=sample.ground_truth,
                )
                for sample in samples
            ]
        )
        try:
            result = evaluate(dataset=dataset, metrics=selected)
            frame = result.to_pandas()
        except Exception as exc:
            logger.exception("ragas_evaluate_failed")
            raise ExternalServiceError(
                detail=f"RAGAS evaluation failed: {exc}"
            ) from exc

        # Column names mirror the metric names; keep only requested, present ones.
        return {
            name: float(frame[name].mean())
            for name in metrics
            if name in frame.columns and len(frame) > 0
        }

    return run
