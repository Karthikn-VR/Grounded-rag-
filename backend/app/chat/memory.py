"""Conversation persistence.

:class:`ChatMemory` is the only layer that reads and writes the database. It maps
rows to API objects: sessions become :class:`StoredSession`, and history comes
back as a chronological list of :class:`ChatMessage` ready to append to the LLM
prompt. Sessions are auto-created lazily by the chat service; writing to a
missing session is a :class:`NotFoundError`.
"""

from __future__ import annotations

from uuid import uuid4

import structlog

from app.core.exceptions import NotFoundError, ValidationError
from app.database.connection import Database
from app.database.models import StoredMessage, StoredSession, now_utc
from app.models.chat import ChatMessage, ChatRole

__all__ = ["ChatMemory"]

_ROLES = tuple(role.value for role in ChatRole)


class ChatMemory:
    """Persists chat sessions and messages to SQLite."""

    def __init__(
        self,
        database: Database,
        logger: structlog.typing.FilteringBoundLogger,
    ) -> None:
        self._db = database
        self._logger = logger

    def create_session(self, *, title: str = "") -> StoredSession:
        """Create and return a new empty session."""
        session_id = uuid4().hex
        created = now_utc()
        self._db.execute(
            "INSERT INTO sessions (id, title, created_at) VALUES (?, ?, ?)",
            (session_id, title, created),
        )
        self._logger.info("session_created", session_id=session_id)
        return StoredSession(id=session_id, title=title, created_at=created)

    def get_session(self, session_id: str) -> StoredSession | None:
        """Return the session row, or ``None`` if it does not exist."""
        row = self._db.query_one(
            "SELECT id, title, created_at FROM sessions WHERE id = ?",
            (session_id,),
        )
        return StoredSession(**row) if row else None

    def list_sessions(self, *, limit: int = 100) -> list[StoredSession]:
        """Return the most recently created sessions first."""
        rows = self._db.query(
            "SELECT id, title, created_at FROM sessions ORDER BY rowid DESC LIMIT ?",
            (limit,),
        )
        return [StoredSession(**row) for row in rows]

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and its messages; return whether anything was removed."""
        cursor = self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cursor.rowcount > 0

    def add_message(
        self,
        session_id: str,
        role: ChatRole | str,
        content: str,
    ) -> StoredMessage:
        """Append one message to a session's history."""
        if self.get_session(session_id) is None:
            raise NotFoundError(detail=f"Session {session_id!r} not found.")
        role_value = role.value if isinstance(role, ChatRole) else role
        if role_value not in _ROLES:
            raise ValidationError(detail=f"Unknown message role {role_value!r}.")
        created = now_utc()
        self._db.execute(
            "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role_value, content, created),
        )
        self._logger.info("message_saved", session_id=session_id, role=role_value)
        return StoredMessage(
            session_id=session_id,
            role=role_value,
            content=content,
            created_at=created,
        )

    def get_history(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[ChatMessage]:
        """Return a session's messages in chronological order, newest ``limit`` only.

        When ``limit`` is set the most recent messages are returned, still in
        ascending order, so the caller can append the current turn at the end.
        """
        if limit is None:
            rows = self._db.query(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
                (session_id,),
            )
        else:
            rows = self._db.query(
                "SELECT role, content FROM ("
                "SELECT id, role, content FROM messages"
                " WHERE session_id = ? ORDER BY id DESC LIMIT ?"
                ") ORDER BY id",
                (session_id, limit),
            )
        return [ChatMessage(role=row["role"], content=row["content"]) for row in rows]

    def message_count(self, session_id: str) -> int:
        """Return how many messages a session holds."""
        row = self._db.query_one(
            "SELECT COUNT(*) AS n FROM messages WHERE session_id = ?",
            (session_id,),
        )
        return int(row["n"])
