"""Structured logging setup.

Uses ``structlog``: a human-friendly console renderer in development and JSON
output in production (``LOG_FORMAT=json``). Standard-library loggers are routed
through the same output stream so third-party logs stay visible.
"""

from __future__ import annotations

import logging
import sys

import structlog

from app.config.constants import LOG_FORMAT_JSON
from app.config.settings import Settings


def configure_logging(settings: Settings) -> None:
    """Configure structlog and the standard-library ``logging`` root logger."""
    level = logging.getLevelName(settings.log_level.upper())

    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if settings.log_format == LOG_FORMAT_JSON:
        renderer: structlog.typing.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )

    # Keep standard-library loggers visible on the same stream.
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=level)
