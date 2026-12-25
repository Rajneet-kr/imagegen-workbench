"""Structured logging configuration using structlog with run_id contextvar."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import Any

import structlog

_RUN_ID_VAR: ContextVar[str | None] = ContextVar("imagegen_run_id", default=None)


def bind_run_id(run_id: str | None) -> None:
    """Bind the active run_id into the current execution context."""
    _RUN_ID_VAR.set(run_id)


def clear_run_id() -> None:
    """Clear the bound run_id from the current execution context."""
    _RUN_ID_VAR.set(None)


def get_run_id() -> str | None:
    """Return the currently bound run_id, if any."""
    return _RUN_ID_VAR.get()


def _inject_run_id(_logger: Any, _method_name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    run_id = _RUN_ID_VAR.get()
    if run_id is not None and "run_id" not in event_dict:
        event_dict["run_id"] = run_id
    return event_dict


def configure_logging(level: int = logging.INFO, *, json_output: bool = False) -> None:
    """Configure structlog and stdlib root logger."""
    logging.basicConfig(level=level, format="%(message)s")
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json_output
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _inject_run_id,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger."""
    return structlog.get_logger(name)
