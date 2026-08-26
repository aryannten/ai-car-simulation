"""Logging configuration, applied once by the CLI.

`CLAUDE.md` bans ``print()`` in library code, which only works if something configures
handlers. That something is the CLI -- never an import. A library that calls
``basicConfig`` at import time silently hijacks the logging of every application that
depends on it.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import ClassVar

__all__ = ["configure_logging"]

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"


class _ColourFormatter(logging.Formatter):
    """Colours the level name when stderr is a terminal."""

    COLOURS: ClassVar[dict[int, str]] = {
        logging.DEBUG: "\033[38;5;244m",
        logging.INFO: "\033[38;5;39m",
        logging.WARNING: "\033[38;5;214m",
        logging.ERROR: "\033[38;5;196m",
        logging.CRITICAL: "\033[1;38;5;196m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        colour = self.COLOURS.get(record.levelno, "")
        # Copy the level name back after formatting; the record is shared and mutating
        # it permanently would leak escape codes into other handlers.
        original = record.levelname
        record.levelname = f"{colour}{original}{self.RESET}" if colour else original
        try:
            return super().format(record)
        finally:
            record.levelname = original


def _supports_colour(stream: object) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def configure_logging(verbosity: int = 0, *, quiet: bool = False) -> None:
    """Install a stderr handler on the ``neatcar`` logger.

    Args:
        verbosity: 0 for INFO, 1 or more for DEBUG.
        quiet: only WARNING and above.

    Idempotent: existing handlers are replaced, so calling this twice does not double
    every line. Logs go to **stderr** so that piping ``neatcar info`` into a file yields
    clean output.
    """
    level = logging.WARNING if quiet else (logging.DEBUG if verbosity >= 1 else logging.INFO)

    handler = logging.StreamHandler(sys.stderr)
    formatter: logging.Formatter
    if _supports_colour(sys.stderr):
        formatter = _ColourFormatter(_FORMAT, datefmt=_DATE_FORMAT)
    else:
        formatter = logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)
    handler.setFormatter(formatter)

    package_logger = logging.getLogger("neatcar")
    for existing in list(package_logger.handlers):
        package_logger.removeHandler(existing)
    package_logger.addHandler(handler)
    package_logger.setLevel(level)
    # Do not hand records to the root logger as well; that is how lines get duplicated
    # when the host application has its own basicConfig.
    package_logger.propagate = False

    # matplotlib's font manager is chatty at DEBUG and drowns out training output.
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
