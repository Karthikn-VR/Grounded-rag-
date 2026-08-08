"""Persistence layer.

SQLite via the standard library (no ORM). :class:`app.database.connection.Database`
owns connections and schema; :class:`app.chat.memory.ChatMemory` maps rows to
chat objects. The vector store remains the source of truth for document chunks;
this database only records chat sessions and messages.
"""

from __future__ import annotations

from app.database.connection import Database
from app.database.models import StoredMessage, StoredSession

__all__ = ["Database", "StoredMessage", "StoredSession"]
