"""Logging configuration for Topic Watch.

Supports plain text (default) and JSON structured logging modes.
Set TOPIC_WATCH_LOG_FORMAT=json to enable JSON output.
"""

import json
import logging
import os
from datetime import UTC, datetime
from typing import Any

from app.check_context import CheckIdFilter
from app.log_redaction import redact_feed_path


class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "check_id": getattr(record, "check_id", "-"),
            # The originating web request, kept separate from check_id (AUG-273):
            # a request-triggered check logs both at once, so the two can be
            # joined even after the check outlives the request that started it.
            "request_id": getattr(record, "request_id", "-"),
            # The scheduler check-all cycle a record's check_id belongs to, if
            # any (AUG-275): every topic check and retry drain launched from
            # the same tick shares this, so a noisy or failed cycle can be
            # reconstructed as one unit.
            "cycle_id": getattr(record, "cycle_id", "-"),
        }
        # Include extra fields if present
        # Standard LogRecord attributes to exclude from extras
        standard_attrs = {
            "name",
            "msg",
            "args",
            "created",
            "relativeCreated",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "filename",
            "module",
            "pathname",
            "thread",
            "threadName",
            "process",
            "processName",
            "levelname",
            "levelno",
            "message",
            "msecs",
            "taskName",
            "check_id",
            "request_id",
            "cycle_id",
        }
        extras = {k: v for k, v in record.__dict__.items() if k not in standard_attrs and not k.startswith("_")}
        if extras:
            log_entry["extra"] = extras

        if record.exc_info and record.exc_info[1]:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, default=str)


def _drop_successful_health_probe(record: logging.LogRecord) -> bool:
    """Reject uvicorn access lines for a ``/health`` request that succeeded.

    The container healthcheck probes every 30 seconds, so these lines outnumbered
    everything else in ``docker compose logs``. A failing probe is still logged.
    uvicorn passes ``(client, method, path, http_version, status)`` as the args.
    """
    args = record.args
    if not isinstance(args, tuple) or len(args) != 5:
        return True
    path, status = args[2], args[4]
    return not (str(path).split("?", 1)[0] == "/health" and status == 200)


def _mask_feed_token(record: logging.LogRecord) -> bool:
    """Mask the Atom feed token in a uvicorn access line; see above for its args."""
    args = record.args
    if isinstance(args, tuple) and len(args) == 5:
        record.args = (*args[:2], redact_feed_path(str(args[2])), *args[3:])
    return True


def setup_logging() -> None:
    """Configure logging based on TOPIC_WATCH_LOG_FORMAT env var.

    If TOPIC_WATCH_LOG_FORMAT=json, uses JSON formatter.
    Otherwise, uses plain text format (default).
    """
    log_format = os.environ.get("TOPIC_WATCH_LOG_FORMAT", "text").lower()
    log_level = os.environ.get("TOPIC_WATCH_LOG_LEVEL", "INFO").upper()
    check_id_filter = CheckIdFilter()

    # httpx logs every request at INFO with its full URL, and webhook URLs carry
    # their token in the path. Importing litellm happens to raise this logger too,
    # but nothing here should depend on that side effect.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # On the logger, not a handler, so it holds for uvicorn's own handler (text
    # mode) and for the root one (JSON mode). addFilter ignores a repeat.
    logging.getLogger("uvicorn.access").addFilter(_drop_successful_health_probe)
    logging.getLogger("uvicorn.access").addFilter(_mask_feed_token)

    if log_format == "json":
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        handler.addFilter(check_id_filter)
        logging.root.handlers.clear()
        logging.root.addHandler(handler)
        logging.root.setLevel(getattr(logging, log_level, logging.INFO))
        # Retarget uvicorn's loggers so their startup/error/access lines flow through
        # the root JSON handler+filter instead of uvicorn's own text formatter. This
        # makes stdout a single all-JSON stream and gives access logs a check_id field.
        # LiteLLM installs its own "LiteLLM" logger with a plain StreamHandler at
        # import time and leaves propagate=True, so without retargeting it too, its
        # warnings render twice: once through its own ANSI handler, once JSON via
        # propagation to root (AUG-249).
        for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "LiteLLM"):
            target_logger = logging.getLogger(name)
            target_logger.handlers = []
            target_logger.propagate = True
    else:
        logging.basicConfig(
            level=getattr(logging, log_level, logging.INFO),
            format="%(asctime)s [%(levelname)s] %(name)s [%(check_id)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        for h in logging.root.handlers:
            h.addFilter(check_id_filter)
