"""Structured stdlib logging configuration for agent-skill-eval."""

from __future__ import annotations

import logging
import os
from typing import Final

from rich.console import Console
from rich.logging import RichHandler

ROOT_LOGGER_NAME: Final[str] = "agent_skill_eval"

_LEVEL_MAP: Final[dict[str, int]] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def resolve_log_level(*, verbose: bool = False, quiet: bool = False, level: str | None = None) -> int:
    """Resolve the effective logging level from CLI flags or ``ASE_LOG_LEVEL``."""
    if verbose and quiet:
        return logging.WARNING
    if verbose:
        return logging.DEBUG
    if quiet:
        return logging.ERROR
    raw = (level or os.environ.get("ASE_LOG_LEVEL") or "WARNING").strip().upper()
    return _LEVEL_MAP.get(raw, logging.WARNING)


def configure_logging(
    *,
    verbose: bool = False,
    quiet: bool = False,
    level: str | None = None,
    stderr_console: Console | None = None,
) -> logging.Logger:
    """Configure the package logger with a single Rich stderr handler."""
    resolved = resolve_log_level(verbose=verbose, quiet=quiet, level=level)
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(resolved)
    logger.propagate = False

    # Replace existing package handlers so repeated CLI invocations stay idempotent.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    handler = RichHandler(
        console=stderr_console or Console(stderr=True),
        show_time=verbose,
        show_path=verbose,
        markup=False,
        rich_tracebacks=verbose,
    )
    handler.setLevel(resolved)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger under the ``agent_skill_eval`` namespace."""
    if not name or name == ROOT_LOGGER_NAME:
        return logging.getLogger(ROOT_LOGGER_NAME)
    if name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
