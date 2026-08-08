"""BM25 keyword retrieval.

:class:`BM25Retriever` is the lexical complement to semantic search: it ranks
chunks by Okapi BM25 relevance, which is exact for acronyms, identifiers, and
rare terms that vector search can drown out. The corpus is the chunk texts of a
collection, read through the vector store, and scored with a hand-rolled BM25
implementation (no external IR library).

Index lifetime: the index is rebuilt from the collection on every search. That
is O(n) per query but guarantees freshness — a document ingested after an
earlier query is always visible, which matters more than build cost for a
portfolio-scale corpus. If the corpus ever grows large, cache the index and
invalidate it on writes instead.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import structlog

from app.config.settings import Settings
from app.retrieval.utils import matches_filter, validate_search_args
from app.vectorstore import (
    ChromaVectorStore,
    MetadataFilter,
    VectorRecord,
    VectorSearchResult,
    VectorStore,
)

__all__ = ["BM25Retriever"]

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "had", "has", "have", "he", "her", "his", "i", "if", "in", "is",
    "it", "its", "of", "on", "or", "our", "she", "so", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "was", "we", "were",
    "what", "when", "which", "who", "will", "with", "you", "your",
))


def _tokenize(text: str) -> list[str]:
    """Lowercase ``text``, split on non-alphanumerics, drop stopwords."""
    return [token for token in _TOKEN_PATTERN.findall(text.lower()) if token not in _STOPWORDS]


@dataclass(frozen=True)
class _BM25Index:
    """Precomputed statistics needed to score a fixed corpus."""

    records: list[VectorRecord]
    postings: dict[str, frozenset[int]]
    term_freqs: list[dict[str, int]]
    doc_lengths: list[int]
    avg_doc_length: float

    @classmethod
    def build(cls, records: list[VectorRecord]) -> _BM25Index:
        """Build the index over ``records``, aligning scores by position."""
        term_freqs: list[dict[str, int]] = [Counter(_tokenize(record.text)) for record in records]
        doc_lengths = [sum(freqs.values()) for freqs in term_freqs]
        postings: dict[str, set[int]] = defaultdict(set)
        for index, freqs in enumerate(term_freqs):
            for term in freqs:
                postings[term].add(index)
        avg_doc_length = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0.0
        return cls(
            records=records,
            postings={term: frozenset(docs) for term, docs in postings.items()},
            term_freqs=term_freqs,
            doc_lengths=doc_lengths,
            avg_doc_length=avg_doc_length,
        )

    def score(self, query_tokens: list[str], k1: float, b: float) -> list[float]:
        """Return one Okapi BM25 score per record, in corpus order.

        Terms absent from the corpus contribute nothing; a record with no
        matching query term scores 0.0.
        """
        count = len(self.records)
        if count == 0:
            return []
        average = self.avg_doc_length or 1.0
        idf: dict[str, float] = {}
        for term in set(query_tokens):
            postings = self.postings.get(term)
            if postings:
                idf[term] = math.log(1.0 + (count - len(postings) + 0.5) / (len(postings) + 0.5))

        scores = [0.0] * count
        for term, term_idf in idf.items():
            for index in self.postings[term]:
                frequency = self.term_freqs[index][term]
                length = self.doc_lengths[index]
                denominator = frequency + k1 * (1.0 - b + b * length / average)
                scores[index] += term_idf * frequency * (k1 + 1.0) / denominator
        return scores


class BM25Retriever:
    """Ranks stored chunks against a query via Okapi BM25 scoring."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        store: VectorStore | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._store = store or ChromaVectorStore(settings, logger)

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        collection: str | None = None,
        where: MetadataFilter | None = None,
    ) -> list[VectorSearchResult]:
        """Return the ``top_k`` chunks that best match ``query`` keywords.

        ``top_k`` and ``collection`` default to the configured values; ``where``
        narrows the corpus before scoring, mirroring the vector store's own
        metadata filter semantics. Scores are unbounded BM25 relevance (higher
        is better) — the facade's hybrid fusion consumes ranks, not raw scores.
        """
        limit = top_k if top_k is not None else self._settings.default_top_k
        name = collection or self._settings.vector_collection
        validate_search_args(query, limit)

        records = self._store.get_all(name)
        if where is not None:
            records = [record for record in records if matches_filter(record.metadata, where)]

        tokens = _tokenize(query)
        if not tokens:
            self._logger.info("bm25_search", collection=name, top_k=limit, terms=0, hits=0)
            return []

        index = _BM25Index.build(records)
        scores = index.score(tokens, self._settings.bm25_k1, self._settings.bm25_b)
        ranked = [
            (record, score)
            for record, score in zip(records, scores, strict=True)
            if score > 0.0
        ]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        results = [
            VectorSearchResult(
                id=record.id,
                score=round(score, 6),
                text=record.text,
                metadata=record.metadata,
            )
            for record, score in ranked[:limit]
        ]
        self._logger.info(
            "bm25_search",
            collection=name,
            top_k=limit,
            terms=len(tokens),
            hits=len(results),
        )
        return results
