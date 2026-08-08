"""RAG evaluation metrics computed from ground truth.

Four metrics, all deterministic and model-free by default:

* :func:`context_precision` — how much of the retrieved context is relevant,
  weighted toward the top of the ranking.
* :func:`context_recall` — what fraction of the known-relevant chunks the
  retriever found.
* :func:`faithfulness` — how much of the answer's claims are supported by the
  context it was grounded in.
* :func:`answer_relevancy` — how similar the generated answer is to a reference
  answer.

The two semantic metrics default to pure lexical implementations (token overlap,
token Jaccard) so they run with zero model downloads, but each accepts an
injectable scorer/similarity callable so a deployment can swap in an LLM or
embedding judge without changing call sites.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MetricResult",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "faithfulness",
    "jaccard_similarity",
    "split_sentences",
    "token_overlap",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# Minimum lexical support for a claim to count as grounded.
_DEFAULT_SUPPORT_THRESHOLD = 0.6


@dataclass(frozen=True)
class MetricResult:
    """A computed metric plus the detail that produced it."""

    score: float
    details: dict[str, Any] = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into non-empty sentences (on ``. ! ?`` boundaries)."""
    if not text or not text.strip():
        return []
    return [part.strip() for part in _SENTENCE_RE.split(text.strip()) if part.strip()]


def token_overlap(claim: str, context: str) -> float:
    """Return the fraction of ``claim``'s tokens that also appear in ``context``."""
    claim_tokens = _tokens(claim)
    if not claim_tokens:
        return 1.0  # nothing to check: vacuously supported
    context_tokens = _tokens(context)
    return len(claim_tokens & context_tokens) / len(claim_tokens)


def jaccard_similarity(left: str, right: str) -> float:
    """Return token Jaccard similarity between two texts (``0.0`` if either is empty)."""
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    union = left_tokens | right_tokens
    if not union:
        return 0.0
    return len(left_tokens & right_tokens) / len(union)


def context_precision(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> MetricResult:
    """Score how much of the retrieval is relevant, weighted to the top.

    Follows the RAGAS definition: for each position whose chunk is relevant add
    precision-at-that-position, then divide by the number of relevant chunks
    retrieved. A retriever that puts every relevant chunk first scores 1.0;
    an empty retrieval or no relevant hits scores 0.0.
    """
    relevant = set(relevant_ids)
    if not retrieved_ids or not relevant:
        return MetricResult(
            0.0,
            {"retrieved": len(retrieved_ids), "relevant_total": len(relevant)},
        )
    hits = 0
    weighted = 0.0
    for position, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant:
            hits += 1
            weighted += hits / position
    if hits == 0:
        return MetricResult(0.0, {"retrieved": len(retrieved_ids), "relevant_retrieved": 0})
    return MetricResult(
        weighted / hits,
        {"retrieved": len(retrieved_ids), "relevant_retrieved": hits},
    )


def context_recall(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> MetricResult:
    """Return the fraction of known-relevant chunks the retriever found.

    When no relevant chunks are labelled the metric is undefined; ``0.0`` is
    returned rather than crediting a retriever for a dataset with no positives.
    """
    relevant = set(relevant_ids)
    if not relevant:
        return MetricResult(0.0, {"relevant_total": 0, "note": "no_relevant_labelled"})
    retrieved = set(retrieved_ids)
    hits = len(relevant & retrieved)
    return MetricResult(
        hits / len(relevant),
        {"relevant_total": len(relevant), "relevant_retrieved": hits},
    )


def faithfulness(
    answer: str,
    context: str,
    *,
    threshold: float = _DEFAULT_SUPPORT_THRESHOLD,
    splitter: Callable[[str], list[str]] | None = None,
    support: Callable[[str, str], float] | None = None,
) -> MetricResult:
    """Return the fraction of the answer's claims supported by ``context``.

    ``splitter`` turns the answer into claims (default: sentence split) and
    ``support(claim, context)`` scores how well the context backs a claim
    (default: token overlap). An empty answer scores ``0.0`` — it produced
    nothing to stand on.
    """
    split = splitter or split_sentences
    score_fn = support or token_overlap
    claims = [claim for claim in split(answer) if claim.strip()]
    if not claims:
        return MetricResult(0.0, {"claims_total": 0, "claims_supported": 0, "reason": "empty_answer"})
    supported = [claim for claim in claims if score_fn(claim, context) >= threshold]
    return MetricResult(
        len(supported) / len(claims),
        {"claims_total": len(claims), "claims_supported": len(supported)},
    )


def answer_relevancy(
    answer: str,
    reference: str,
    *,
    similarity: Callable[[str, str], float] | None = None,
) -> MetricResult:
    """Return how similar ``answer`` is to a ``reference`` answer.

    The default similarity is token Jaccard; pass an embedding cosine or an LLM
    judge via ``similarity`` for a semantic measure.
    """
    sim = similarity or jaccard_similarity
    score = sim(answer, reference)
    return MetricResult(score, {"answer_chars": len(answer), "reference_chars": len(reference)})


def _tokens(text: str) -> set[str]:
    """Return lowercased alphanumeric tokens for lexical scoring."""
    return set(_TOKEN_RE.findall(text.lower()))
