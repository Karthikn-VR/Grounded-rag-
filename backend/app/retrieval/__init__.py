"""Retrieval package.

Exposes the mode-selecting :class:`Retriever` facade and the semantic, BM25,
hybrid (RRF fusion), and rerank (hybrid + cross-encoder) strategies.
"""

from __future__ import annotations

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import Reranker, RerankRetriever
from app.retrieval.retriever import Retriever
from app.retrieval.semantic import SemanticRetriever

__all__ = [
    "BM25Retriever",
    "HybridRetriever",
    "RerankRetriever",
    "Reranker",
    "Retriever",
    "SemanticRetriever",
]
