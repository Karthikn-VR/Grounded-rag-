"""Vector store helpers.

Chroma (and most vector DBs) only accept primitive metadata values — strings,
integers, floats, and booleans. :func:`sanitize_metadata` drops anything else
(such as ``None``, dicts, or lists) rather than failing the whole batch, and
:func:`validate_dimension` guards against mismatched embedding sizes.
"""

from __future__ import annotations

from typing import Any

from app.core.exceptions import ValidationError

__all__ = ["sanitize_metadata", "validate_dimension"]

# ``bool`` is a subclass of ``int``, so this tuple also admits booleans.
_PRIMITIVE_TYPES: tuple[type, ...] = (str, int, float)


def sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Return a copy of ``metadata`` containing only store-safe primitive values.

    Non-primitive values (``None``, dicts, lists, sets, ...) are dropped; the
    caller's dict is never mutated.
    """
    if not metadata:
        return {}
    return {key: value for key, value in metadata.items() if isinstance(value, _PRIMITIVE_TYPES)}


def validate_dimension(vectors: list[list[float]], dimension: int) -> None:
    """Raise :class:`ValidationError` unless every vector has ``dimension`` dims."""
    for vector in vectors:
        if len(vector) != dimension:
            raise ValidationError(
                detail=f"Vector dimension {len(vector)} does not match expected {dimension}."
            )
