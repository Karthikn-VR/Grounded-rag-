"""FastAPI application entrypoint.

The :func:`create_app` factory builds the app so that tests and different
deployments can construct independent instances with their own configuration.
A module-level ``app`` instance is exported as the ASGI entrypoint for
``uvicorn app.main:app``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.dependencies import get_current_user
from app.api.routes.auth import router as auth_router
from app.api.routes.chat import router as chat_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.search import router as search_router
from app.config.constants import APP_DESCRIPTION, APP_NAME, APP_VERSION
from app.config.logging import configure_logging
from app.config.settings import get_settings
from app.core.exceptions import register_exception_handlers

logger = structlog.get_logger(__name__)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info("application_starting", app=APP_NAME, version=APP_VERSION, env=settings.app_env)
        yield
        logger.info("application_stopping", app=APP_NAME)

    app = FastAPI(
        title=APP_NAME,
        description=APP_DESCRIPTION,
        version=APP_VERSION,
        lifespan=lifespan,
        docs_url=f"{settings.api_v1_prefix}/docs" if settings.app_env != "production" else None,
        redoc_url=f"{settings.api_v1_prefix}/redoc" if settings.app_env != "production" else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(health_router, prefix=settings.api_v1_prefix)
    app.include_router(auth_router, prefix=settings.api_v1_prefix)

    # Everything except health and auth requires a valid bearer token.
    protected = [Depends(get_current_user)]
    app.include_router(
        documents_router,
        prefix=settings.api_v1_prefix,
        dependencies=protected,
    )
    app.include_router(search_router, prefix=settings.api_v1_prefix, dependencies=protected)
    app.include_router(chat_router, prefix=settings.api_v1_prefix, dependencies=protected)

    return app


app = create_app()
