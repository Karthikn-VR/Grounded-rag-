"""Domain exception hierarchy and FastAPI exception handlers.

Business code raises :class:`AppError` subclasses instead of returning error
payloads. Registered handlers convert every error — domain, HTTP, validation,
or unhandled — into a consistent JSON envelope:

.. code-block:: json

    {"error": {"code": "not_found", "detail": "Document not found."}}

Internal details are never leaked outside ``development`` environments.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError as FastAPIRequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config.settings import get_settings

logger = structlog.get_logger(__name__)


class AppError(Exception):
    """Base class for all application errors."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "internal_error"
    detail: str = "An unexpected error occurred."

    def __init__(
        self,
        detail: str | None = None,
        *,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        self.detail = detail if detail is not None else self.detail
        self.code = code if code is not None else self.code
        if status_code is not None:
            self.status_code = status_code
        super().__init__(self.detail)


class NotFoundError(AppError):
    """Requested resource does not exist."""

    status_code = status.HTTP_404_NOT_FOUND
    code = "not_found"
    detail = "Resource not found."


class ConflictError(AppError):
    """Request conflicts with the current state of the resource."""

    status_code = status.HTTP_409_CONFLICT
    code = "conflict"
    detail = "Resource already exists."


class UnauthorizedError(AppError):
    """Request lacks valid authentication."""

    status_code = status.HTTP_401_UNAUTHORIZED
    code = "unauthorized"
    detail = "Authentication required."


class ForbiddenError(AppError):
    """Authenticated caller lacks permission."""

    status_code = status.HTTP_403_FORBIDDEN
    code = "forbidden"
    detail = "Insufficient permissions."


class ValidationError(AppError):
    """Request body or parameters failed validation."""

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "validation_error"
    detail = "Request validation failed."


class GuardrailError(AppError):
    """An input or output policy check blocked the request."""

    status_code = status.HTTP_400_BAD_REQUEST
    code = "guardrail_blocked"
    detail = "Request blocked by guardrails."


class ExternalServiceError(AppError):
    """An upstream dependency (LLM, vector store, database) failed."""

    status_code = status.HTTP_502_BAD_GATEWAY
    code = "upstream_error"
    detail = "An upstream service failed."


class ServiceUnavailableError(AppError):
    """A required service is temporarily unavailable."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "service_unavailable"
    detail = "Service temporarily unavailable."


class IngestionError(AppError):
    """A document could not be read, parsed, or normalized."""

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "ingestion_error"
    detail = "The document could not be ingested."


class UnsupportedFormatError(IngestionError):
    """The document format is not among the supported ingestion types."""

    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    code = "unsupported_format"
    detail = "Unsupported document format."


class FileSizeError(IngestionError):
    """The document exceeds the configured upload size limit."""

    status_code = status.HTTP_413_CONTENT_TOO_LARGE
    code = "file_too_large"
    detail = "The document exceeds the maximum allowed size."


def _error_payload(exc: AppError) -> dict[str, Any]:
    """Build the standard error envelope for an application error."""
    return {"error": {"code": exc.code, "detail": exc.detail}}


def _register_app_error_handler(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=_error_payload(exc))


def _register_http_exception_handler(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        logger.warning("http_exception", status_code=exc.status_code, detail=exc.detail, path=request.url.path)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": "http_error", "detail": str(exc.detail)}},
        )


def _register_validation_error_handler(app: FastAPI) -> None:
    @app.exception_handler(FastAPIRequestValidationError)
    async def handle_validation_error(request: Request, exc: FastAPIRequestValidationError) -> JSONResponse:
        logger.warning("request_validation_error", errors=exc.errors(), path=request.url.path)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "error": {
                    "code": "validation_error",
                    "detail": "Request validation failed.",
                    "errors": exc.errors(),
                }
            },
        )


def _register_unhandled_error_handler(app: FastAPI) -> None:
    @app.exception_handler(Exception)
    async def handle_unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception", method=request.method, path=request.url.path)
        settings = get_settings()
        detail = str(exc) if settings.app_env == "development" else "An unexpected error occurred."
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": {"code": "internal_error", "detail": detail}},
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Register all custom exception handlers on a FastAPI application."""
    _register_app_error_handler(app)
    _register_http_exception_handler(app)
    _register_validation_error_handler(app)
    _register_unhandled_error_handler(app)
