"""Token issuance endpoint.

The single public auth route: ``POST /auth/token`` exchanges valid credentials
for a bearer token. Everything else except ``/health`` is protected by the
:func:`get_current_user` dependency.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.dependencies import get_auth_service, get_logger
from app.auth.service import AuthService
from app.core.exceptions import UnauthorizedError
from app.models.auth import TokenResponse

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    """Credentials for a login attempt."""

    username: str
    password: str


@router.post(
    "/token",
    response_model=TokenResponse,
    summary="Exchange credentials for a bearer token",
)
def issue_token(
    request: LoginRequest,
    auth: AuthService = Depends(get_auth_service),
    logger: structlog.typing.FilteringBoundLogger = Depends(get_logger),
) -> TokenResponse:
    """Authenticate and mint a JWT, or reject with 401."""
    if not auth.authenticate(request.username, request.password):
        raise UnauthorizedError(detail="Invalid username or password.")
    logger.info("login_succeeded", username=request.username)
    return auth.issue_token(request.username)
