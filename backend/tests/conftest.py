"""Shared test fixtures and logging configuration.

Logging is silenced (WARNING and above) for the whole session so ingestion
service logs do not drown out test output.
"""

from __future__ import annotations

import pytest

from app.config.logging import configure_logging
from app.config.settings import Settings


@pytest.fixture(scope="session", autouse=True)
def _quiet_logging() -> None:
    configure_logging(Settings(log_level="WARNING"))
