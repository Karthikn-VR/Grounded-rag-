"""Stateless security primitives.

Hand-rolled over the standard library (no JWT or passlib dependency):

- :func:`create_token` / :func:`decode_token` implement a compact HS256 JWT with
  a constant-time signature comparison and a strict ``exp`` check;
- :func:`hash_password` / :func:`verify_password` implement PBKDF2-HMAC-SHA256
  with a random per-password salt, storing iterations alongside the digest so
  the cost can be raised later without invalidating existing hashes.

Errors are domain-typed: a malformed token raises :class:`TokenInvalidError`
and an expired one :class:`TokenExpiredError`, both subclasses of
:class:`TokenError`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

__all__ = [
    "TokenError",
    "TokenExpiredError",
    "TokenInvalidError",
    "create_token",
    "decode_token",
    "hash_password",
    "verify_password",
]

_PBKDF2_SALT_BYTES = 16


class TokenError(Exception):
    """A token could not be validated."""


class TokenInvalidError(TokenError):
    """The token is malformed, tampered with, or not an HS256 JWT."""


class TokenExpiredError(TokenError):
    """The token's ``exp`` claim is in the past."""


def create_token(
    subject: str,
    secret: str,
    expires_minutes: int,
    *,
    now: float | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Build a signed HS256 JWT with ``sub``, ``iat``, and ``exp`` claims."""
    header = {"alg": "HS256", "typ": "JWT"}
    issued = int(now if now is not None else time.time())
    payload: dict[str, Any] = {
        "sub": subject,
        "iat": issued,
        "exp": issued + int(expires_minutes * 60),
    }
    if extra_claims:
        payload.update(extra_claims)
    signing_input = f"{_b64url(json.dumps(header, separators=(',', ':')).encode())}." \
        f"{_b64url(json.dumps(payload, separators=(',', ':')).encode())}"
    signature = hmac.new(secret.encode(), signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url(signature)}"


def decode_token(
    token: str,
    secret: str,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Verify and decode a token, raising :class:`TokenError` when invalid."""
    try:
        header_b64, payload_b64, signature_b64 = token.split(".")
    except ValueError:
        raise TokenInvalidError() from None
    signing_input = f"{header_b64}.{payload_b64}"
    expected = hmac.new(secret.encode(), signing_input.encode(), hashlib.sha256).digest()
    try:
        provided = _b64url_decode(signature_b64)
        payload = json.loads(_b64url_decode(payload_b64))
    except Exception as exc:
        raise TokenInvalidError() from exc
    if not hmac.compare_digest(expected, provided):
        raise TokenInvalidError()
    current = int(now if now is not None else time.time())
    exp = payload.get("exp")
    if not isinstance(exp, int) or current >= exp:
        raise TokenExpiredError()
    return payload


def hash_password(
    password: str,
    *,
    iterations: int,
    salt: bytes | None = None,
) -> str:
    """Hash a password as ``pbkdf2_sha256$<iterations>$<salt_hex>$<digest_hex>``."""
    salt = salt or secrets.token_bytes(_PBKDF2_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Check ``password`` against a stored hash, returning ``False`` on any mismatch."""
    try:
        _scheme, iterations, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        int(iterations),
    )
    return hmac.compare_digest(digest.hex(), digest_hex)


def _b64url(data: bytes) -> str:
    """Base64url-encode without padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    """Decode a base64url segment, restoring any stripped padding."""
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)
