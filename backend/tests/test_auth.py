"""Phase 16 — JWT auth tests.

Security primitives are deterministic and offline; the AuthService exercises a
tmp SQLite database; and the endpoint tests drive the real FastAPI app with
``get_auth_service`` overridden so no secret or production DB is touched.
PBKDF2 iterations are lowered to 1000 so hashing is fast in tests.
"""

from __future__ import annotations

import pytest
import structlog
from fastapi.testclient import TestClient

from app.api.dependencies import get_auth_service, get_indexing_service
from app.auth.service import AuthService
from app.config.settings import Settings
from app.core.exceptions import UnauthorizedError
from app.core.security import (
    TokenExpiredError,
    TokenInvalidError,
    create_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.ingestion.indexing import IndexingService
from app.main import create_app
from app.vectorstore import VectorRecord, VectorStore

API = "/api/v1"
SECRET = "test-secret"


def _logger() -> structlog.typing.FilteringBoundLogger:
    return structlog.get_logger("test_auth")


def _auth_service(tmp_path) -> AuthService:
    settings = Settings(
        secret_key=SECRET,
        auth_username="admin",
        auth_password="hunter2",
        auth_pbkdf2_iterations=1000,
        database_path=str(tmp_path / "auth.db"),
    )
    return AuthService(settings, _logger(), iterations=1000)


class _EmptyStore(VectorStore):
    """Vector store stub returning no documents."""

    def ensure_collection(self, name: str, dimension: int) -> None:
        pass

    def add(self, name: str, records: list[VectorRecord]) -> None:
        pass

    def upsert(self, name: str, records: list[VectorRecord]) -> None:
        pass

    def update(self, name: str, records: list[VectorRecord]) -> None:
        pass

    def get(self, name: str, ids: list[str], *, include_vectors: bool = False) -> list[VectorRecord]:
        return []

    def get_all(self, name: str) -> list[VectorRecord]:
        return []

    def delete(self, name: str, *, ids: list[str] | None = None, where: dict | None = None) -> None:
        pass

    def search(self, name: str, query_vector: list[float], top_k: int, *, where: dict | None = None):
        return []

    def count(self, name: str) -> int:
        return 0


# --------------------------------------------------------------------------- #
# Security primitives
# --------------------------------------------------------------------------- #
def test_token_roundtrip() -> None:
    token = create_token("admin", SECRET, 60)
    payload = decode_token(token, SECRET)
    assert payload["sub"] == "admin"
    assert payload["exp"] - payload["iat"] == 3600


def test_tampered_token_is_rejected() -> None:
    token = create_token("admin", SECRET, 60)
    header, payload, signature = token.split(".")
    forged = f"{header}.{payload[:-2]}x.{signature}"
    with pytest.raises(TokenInvalidError):
        decode_token(forged, SECRET)


def test_wrong_secret_is_rejected() -> None:
    token = create_token("admin", SECRET, 60)
    with pytest.raises(TokenInvalidError):
        decode_token(token, "other-secret")


def test_malformed_token_is_rejected() -> None:
    with pytest.raises(TokenInvalidError):
        decode_token("just-two-parts", SECRET)


def test_expired_token_is_rejected() -> None:
    token = create_token("admin", SECRET, 60, now=1_000_000)
    with pytest.raises(TokenExpiredError):
        decode_token(token, SECRET, now=1_000_000 + 3601)


def test_password_hash_and_verify() -> None:
    stored = hash_password("s3cret!", iterations=1000)
    assert verify_password("s3cret!", stored)
    assert not verify_password("wrong", stored)


def test_password_hash_is_salted() -> None:
    first = hash_password("same", iterations=1000)
    second = hash_password("same", iterations=1000)
    assert first != second
    assert verify_password("same", first)
    assert verify_password("same", second)


def test_verify_password_bad_format_returns_false() -> None:
    assert not verify_password("x", "not-a-hash")


# --------------------------------------------------------------------------- #
# AuthService
# --------------------------------------------------------------------------- #
def test_authenticate_seeded_user(tmp_path) -> None:
    auth = _auth_service(tmp_path)
    assert auth.authenticate("admin", "hunter2")
    assert not auth.authenticate("admin", "wrong")
    assert not auth.authenticate("unknown", "hunter2")


def test_seed_user_created_once(tmp_path) -> None:
    first = _auth_service(tmp_path)
    second = _auth_service(tmp_path)
    rows = first._database.query("SELECT username FROM users")
    assert len(rows) == 1
    assert second.authenticate("admin", "hunter2")


def test_issue_and_verify_token(tmp_path) -> None:
    auth = _auth_service(tmp_path)
    token = auth.issue_token("admin")
    assert token.token_type == "bearer"
    assert token.expires_in == 60 * 60
    assert auth.get_current_user(f"Bearer {token.access_token}") == "admin"


def test_missing_authorization_header_raises(tmp_path) -> None:
    auth = _auth_service(tmp_path)
    with pytest.raises(UnauthorizedError):
        auth.get_current_user(None)


def test_invalid_token_raises(tmp_path) -> None:
    auth = _auth_service(tmp_path)
    with pytest.raises(UnauthorizedError):
        auth.get_current_user("Bearer not-a-jwt")


def test_expired_token_raises(tmp_path) -> None:
    auth = _auth_service(tmp_path)
    expired = create_token("admin", SECRET, 60, now=1_000_000)
    with pytest.raises(UnauthorizedError):
        auth.get_current_user(f"Bearer {expired}")


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
@pytest.fixture
def client(tmp_path):
    app = create_app()
    auth = _auth_service(tmp_path)
    app.dependency_overrides[get_auth_service] = lambda: auth
    with TestClient(app) as test_client:
        yield test_client


def test_token_endpoint_issues_token(client) -> None:
    response = client.post(f"{API}/auth/token", json={"username": "admin", "password": "hunter2"})
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["username"] == "admin"
    assert body["expires_in"] == 3600
    assert body["access_token"]


def test_token_endpoint_rejects_wrong_password(client) -> None:
    response = client.post(f"{API}/auth/token", json={"username": "admin", "password": "nope"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_protected_route_rejects_missing_token(client, tmp_path) -> None:
    response = client.get(f"{API}/documents")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_protected_route_accepts_valid_token(client, tmp_path) -> None:
    token = client.post(f"{API}/auth/token", json={"username": "admin", "password": "hunter2"}).json()["access_token"]
    app = client.app
    indexer = IndexingService(Settings(), _logger(), store=_EmptyStore())
    app.dependency_overrides[get_indexing_service] = lambda: indexer
    response = client.get(f"{API}/documents", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json() == []


def test_health_remains_public(client) -> None:
    response = client.get(f"{API}/health")
    assert response.status_code == 200
