"""Structured logging via structlog.

Mirrors the original pino / pino-pretty split: human-friendly console output in
development, JSON in production (keyed off APP_ENV). Structured key/value context
is passed the same way it was to pino, e.g. ``log.info("Done", video_id=id)``.
"""

from __future__ import annotations

import logging
import os

import structlog


def configure_logging() -> None:
    """Configure structlog once at process start (idempotent)."""
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    is_production = os.environ.get("APP_ENV") == "production"

    logging.basicConfig(format="%(message)s", level=level)

    renderer = (
        structlog.processors.JSONRenderer()
        if is_production
        else structlog.dev.ConsoleRenderer(colors=True)
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound logger. Call ``configure_logging()`` once before first use."""
    return structlog.get_logger(name)
