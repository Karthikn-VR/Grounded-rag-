"""Health-check endpoint.

Exposes a liveness probe for load balancers and orchestrators. Returns only
static service metadata — no expensive dependency checks, so it stays cheap
and always safe to call.
"""

from __future__ import annotations

from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.dependencies import get_logger, get_settings
from app.config.constants import APP_NAME, APP_VERSION
from app.config.settings import Settings

router = APIRouter(prefix="/health", tags=["health"])


class HealthResponse(BaseModel):
    """Payload returned by the health endpoint."""

    status: str
    service: str
    version: str
    environment: str
    timestamp: str


@router.get("", response_model=HealthResponse, summary="Liveness probe")
def health_check(
    settings: Settings = Depends(get_settings),
    logger: structlog.typing.FilteringBoundLogger = Depends(get_logger),
) -> HealthResponse:
    """Return service identity and liveness status."""
    logger.info("health_check_requested")
    return HealthResponse(
        status="ok",
        service=APP_NAME,
        version=APP_VERSION,
        environment=settings.app_env,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
