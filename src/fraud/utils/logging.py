"""JSON structured logging and operation timing helpers."""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Callable
from functools import wraps
from typing import Any, ParamSpec, TypeVar

Param = ParamSpec("Param")
Result = TypeVar("Result")


class JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        return json.dumps(payload, default=str)


class StructuredLogger:
    """Small adapter that exposes structured keyword fields."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _log(self, level: int, message: str, **fields: Any) -> None:
        record_fields = {"extra_fields": fields}
        self._logger.log(level, message, extra=record_fields)

    def debug(self, message: str, **fields: Any) -> None:
        self._log(logging.DEBUG, message, **fields)

    def info(self, message: str, **fields: Any) -> None:
        self._log(logging.INFO, message, **fields)

    def warning(self, message: str, **fields: Any) -> None:
        self._log(logging.WARNING, message, **fields)

    def error(self, message: str, **fields: Any) -> None:
        self._log(logging.ERROR, message, **fields)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure the root logger for JSON output to standard error."""

    root = logging.getLogger()
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str) -> StructuredLogger:
    """Get a structured logger adapter for a module."""

    return StructuredLogger(logging.getLogger(name))


def timing(
    operation: str | None = None,
) -> Callable[[Callable[Param, Result]], Callable[Param, Result]]:
    """Log operation duration in milliseconds around a synchronous function."""

    def decorator(function: Callable[Param, Result]) -> Callable[Param, Result]:
        @wraps(function)
        def wrapper(*args: Param.args, **kwargs: Param.kwargs) -> Result:
            logger = get_logger(function.__module__)
            operation_name = operation or function.__name__
            started = time.perf_counter()
            try:
                result = function(*args, **kwargs)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                logger.error(
                    "Operation failed",
                    operation=operation_name,
                    duration_ms=round(elapsed_ms, 3),
                    error_type=type(exc).__name__,
                )
                raise

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "Operation completed",
                operation=operation_name,
                duration_ms=round(elapsed_ms, 3),
            )
            return result

        return wrapper

    return decorator
