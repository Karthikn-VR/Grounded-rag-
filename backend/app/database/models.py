"""Database schema and row types.

The schema keeps chat state only — sessions and messages. Documents and chunks
already live in the vector store, so duplicating them here would only risk
drift. Timestamps are UTC ISO-8601 strings written by :func:`now_utc`.

``StoredMessage`` / ``StoredSession`` are plain records (not pydantic models)
mirroring a database row; the API-facing chat models live in
:mod:`app.models.chat`.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session
    ON messages (session_id, id);

CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
"""


def now_utc() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.datetime.now(datetime.UTC).isoformat()


@dataclass(frozen=True)
class StoredSession:
    """A persisted conversation session."""

    id: str
    title: str
    created_at: str


@dataclass(frozen=True)
class StoredMessage:
    """A persisted message row."""

    session_id: str
    role: str
    content: str
    created_at: str
