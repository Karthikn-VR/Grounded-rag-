"""SQLite connection management.

:class:`Database` wraps stdlib :mod:`sqlite3` with a single persistent
connection opened lazily on first use. This matters for ``:memory:`` databases
— a fresh connection each call would silently create an empty database every
time — and keeps file databases in WAL mode with a busy timeout so concurrent
readers/writers do not stall. ``check_same_thread=False`` lets one instance be
shared across FastAPI's threadpool; SQLite serializes access internally.

Every public method wraps work in a transaction via ``with conn:``, so a raise
inside a call rolls the statement back. Queries return plain ``dict`` rows for
ergonomics; the schema lives in :mod:`app.database.models`.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import structlog

from app.config.settings import Settings
from app.database.models import SCHEMA_SQL

__all__ = ["Database"]


class Database:
    """Owns one SQLite connection and applies the schema on demand."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        path: str | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._path = path or settings.database_path
        self._conn: sqlite3.Connection | None = None

    @property
    def path(self) -> str:
        """Return the resolved database path."""
        return self._path

    def init_schema(self) -> None:
        """Create the tables and indexes if they do not exist yet."""
        with self._session() as conn:
            conn.executescript(SCHEMA_SQL)
        self._logger.info("schema_initialized", path=self._path)

    def execute(
        self,
        sql: str,
        params: Sequence[Any] = (),
    ) -> sqlite3.Cursor:
        """Run a single statement, returning the cursor for ``lastrowid``/``rowcount``."""
        with self._session() as conn:
            return conn.execute(sql, params)

    def executemany(self, sql: str, seq: Sequence[Sequence[Any]]) -> None:
        """Run one statement for every parameter tuple in ``seq``."""
        with self._session() as conn:
            conn.executemany(sql, seq)

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        """Return all matching rows as dictionaries."""
        with self._session() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        """Return the first matching row as a dictionary, or ``None``."""
        with self._session() as conn:
            row = conn.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def close(self) -> None:
        """Close the underlying connection, if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        """Yield the shared connection inside a commit/rollback transaction."""
        if self._conn is None:
            self._conn = self._open()
        conn = self._conn
        with conn:
            yield conn

    def _open(self) -> sqlite3.Connection:
        """Open (once) the underlying connection with pragmas applied."""
        if self._path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self._path)) or ".", exist_ok=True)
        conn = sqlite3.connect(self._path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if self._path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA busy_timeout = 5000")
        return conn
