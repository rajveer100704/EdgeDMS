"""
Structured production logging for the DMS pipeline.

Uses JSON structured logging for machine-parseable output in production,
and human-readable colored output for development.

Design Decisions:
    - All log entries include component name (capture, inference, dms).
    - Performance-critical paths use DEBUG level — no overhead in prod.
    - WARNING/ERROR always include context (frame seq, model name, latency).
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Optional


class StructuredFormatter(logging.Formatter):
    """JSON-structured log formatter for production environments."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        if record.exc_info and record.exc_info[0]:
            log_entry["exception"] = self.formatException(record.exc_info)

        # Include extra fields if present
        for key in ("component", "latency_ms", "fps", "frame_seq"):
            if hasattr(record, key):
                log_entry[key] = getattr(record, key)

        return json.dumps(log_entry)


class DevFormatter(logging.Formatter):
    """Human-readable colored formatter for development."""

    COLORS = {
        "DEBUG": "\033[36m",     # Cyan
        "INFO": "\033[32m",      # Green
        "WARNING": "\033[33m",   # Yellow
        "ERROR": "\033[31m",     # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        timestamp = self.formatTime(record, datefmt="%H:%M:%S")
        return (
            f"{color}{timestamp} [{record.levelname:>7}] "
            f"{record.name}: {record.getMessage()}{self.RESET}"
        )


def setup_logging(
    level: str = "INFO",
    structured: bool = False,
    log_file: Optional[str] = None,
) -> None:
    """Configure logging for the DMS system.

    Args:
        level: Log level ("DEBUG", "INFO", "WARNING", "ERROR").
        structured: If True, use JSON output. If False, use colored dev output.
        log_file: Optional file path for log output.
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    root.handlers.clear()

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    if structured:
        console.setFormatter(StructuredFormatter())
    else:
        console.setFormatter(DevFormatter())
    root.addHandler(console)

    # File handler (optional)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(StructuredFormatter())  # Always JSON for files
        root.addHandler(file_handler)

    # Suppress noisy third-party loggers
    logging.getLogger("onnxruntime").setLevel(logging.WARNING)
    logging.getLogger("ultralytics").setLevel(logging.WARNING)

    root.info(f"Logging configured: level={level}, structured={structured}")
