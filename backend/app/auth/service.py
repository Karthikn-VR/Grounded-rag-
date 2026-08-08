"""Authentication service.

:class:`AuthService` owns the single configured account: the user is seeded into
the database on first use (password stored as a PBKDF2 hash), ``authenticate``
verifies credentials in constant time, and ``issue_token`` mints an HS256 JWT.
Tokens carry only ``sub``/``iat``/``exp`` and are verified statelessly, so no
session store is needed.

The password-hashing cost is a settings knob (``auth_pbkdf2_iterations``) so
tests can use a low iteration count while production stays expensive.
"""

from __future__ import annotations

import structlog

from app.config.settings import Settings
from app.core.exceptions import UnauthorizedError
from app.core.security import (
    TokenError,
    TokenExpiredError,
    create_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.database.connection import Database
from app.database.models import now_utc
from app.models.auth import TokenResponse

__all__ = ["AuthService"]


class AuthService:
    """Validates credentials and issues/verifies bearer tokens."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        database: Database | None = None,
        iterations: int | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._database = database or Database(settings, logger)
        self._iterations = iterations or settings.auth_pbkdf2_iterations
        self._dummy_hash = hash_password("dummy-password", iterations=self._iterations)
        self._ensure_seed_user()

    def authenticate(self, username: str, password: str) -> bool:
        """Return whether the credentials match the stored account.

        A missing user still runs a dummy verification so timing does not reveal
        whether a username exists.
        """
        row = self._database.query_one(
            "SELECT password_hash FROM users WHERE username = ?",
            (username,),
        )
        stored = row["password_hash"] if row else self._dummy_hash
        return verify_password(password, stored)

    def issue_token(self, username: str) -> TokenResponse:
        """Mint a bearer token for ``username`` with the configured lifetime."""
        expires_minutes = self._settings.access_token_expire_minutes
        token = create_token(username, self._settings.secret_key, expires_minutes)
        self._logger.info("token_issued", username=username, expires_minutes=expires_minutes)
        return TokenResponse(
            access_token=token,
            expires_in=expires_minutes * 60,
            username=username,
        )

    def get_current_user(self, authorization: str | None) -> str:
        """Resolve the ``Authorization`` header to an authenticated username.

        Raises :class:`UnauthorizedError` for a missing, malformed, invalid, or
        expired token.
        """
        if not authorization or not authorization.lower().startswith("bearer "):
            raise UnauthorizedError(detail="Missing or malformed Authorization header.")
        token = authorization.split(" ", 1)[1].strip()
        try:
            payload = decode_token(token, self._settings.secret_key)
        except TokenExpiredError:
            raise UnauthorizedError(detail="Token has expired.") from None
        except TokenError:
            raise UnauthorizedError(detail="Invalid token.") from None
        return str(payload["sub"])

    def _ensure_seed_user(self) -> None:
        """Create the configured account on first use, if absent."""
        self._database.init_schema()
        existing = self._database.query_one(
            "SELECT username FROM users WHERE username = ?",
            (self._settings.auth_username,),
        )
        if existing is not None:
            return
        password_hash = hash_password(self._settings.auth_password, iterations=self._iterations)
        self._database.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (self._settings.auth_username, password_hash, now_utc()),
        )
        self._logger.info("seed_user_created", username=self._settings.auth_username)
