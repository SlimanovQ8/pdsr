"""Project-wide logging. Use ``get_logger(__name__)`` — never ``print``."""

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%H:%M:%S"
_configured = False


def _configure_root() -> None:
    global _configured
    if _configured:
        return
    root = logging.getLogger("pdsr")
    root.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    root.addHandler(handler)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``pdsr`` hierarchy.

    Args:
        name: Usually ``__name__`` of the calling module.
    """
    _configure_root()
    if not name.startswith("pdsr"):
        name = f"pdsr.{name}"
    return logging.getLogger(name)


def add_file_handler(path: Path) -> None:
    """Also write all pdsr logs to ``path`` (used inside run directories).

    Args:
        path: Log file destination; parent directories are created.
    """
    _configure_root()
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    logging.getLogger("pdsr").addHandler(handler)
