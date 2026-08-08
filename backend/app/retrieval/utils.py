"""Shared helpers for retrieval strategies.

:func:`validate_search_args` enforces the query/top-k contract every strategy
promises, and :func:`matches_filter` evaluates a Chroma-style ``where`` clause
against record metadata so BM25 (which scores in memory rather than inside the
vector store) narrows results exactly like a vector search would.
"""

from __future__ import annotations

from typing import Any

from app.core.exceptions import ValidationError
from app.vectorstore import MetadataFilter

__all__ = ["matches_filter", "validate_search_args"]

_COMPARISON_OPS = ("$gt", "$gte", "$lt", "$lte")
_LOGICAL_KEYS = ("$and", "$or")


def validate_search_args(query: str, top_k: int) -> None:
    """Reject queries and limits that cannot produce a meaningful search."""
    if not query or not query.strip():
        raise ValidationError(detail="Query must be non-empty text.")
    if top_k < 1:
        raise ValidationError(detail=f"top_k must be at least 1, got {top_k}.")


def matches_filter(metadata: dict[str, Any], where: MetadataFilter | None) -> bool:
    """Return whether ``metadata`` satisfies a ``where`` clause.

    Supports plain equality (``{"page": 2}``), the ``$eq``/``$ne``/``$gt``/
    ``$gte``/``$lt``/``$lte`` operators, and ``$and``/``$or`` combinators —
    the subset of Chroma's where syntax the store itself accepts.
    """
    if where is None:
        return True
    for key, condition in where.items():
        if key in _LOGICAL_KEYS:
            clauses = condition if isinstance(condition, list) else [condition]
            matches = [matches_filter(metadata, clause) for clause in clauses]
            if key == "$and" and not all(matches):
                return False
            if key == "$or" and not any(matches):
                return False
            continue
        value = metadata.get(key)
        if isinstance(condition, dict):
            if not _match_operator(value, condition):
                return False
        elif value != condition:
            return False
    return True


def _match_operator(value: Any, condition: dict[str, Any]) -> bool:
    """Evaluate an operator clause like ``{"$gt": 1}`` against ``value``."""
    for op, expected in condition.items():
        if op == "$eq":
            if value != expected:
                return False
        elif op == "$ne":
            if value == expected:
                return False
        elif op in _COMPARISON_OPS:
            if not _compare(value, op, expected):
                return False
        else:
            return False  # unsupported operator: clause cannot match
    return True


def _compare(value: Any, op: str, expected: Any) -> bool:
    """Apply a comparison operator, treating mixed-type comparisons as false."""
    try:
        if op == "$gt":
            return value > expected
        if op == "$gte":
            return value >= expected
        if op == "$lt":
            return value < expected
        return value <= expected
    except TypeError:
        return False
