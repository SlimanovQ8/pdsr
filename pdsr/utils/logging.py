"""Project-wide logging. Use ``get_logger(__name__)`` - never ``print``."""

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


_file_handler: logging.FileHandler | None = None


def add_file_handler(path: Path) -> None:
    """Write all pdsr logs to ``path`` (used inside run directories).

    Replaces (and closes) any previously installed file handler so multi-run
    sessions don't cross-contaminate each other's ``train.log`` or leak open
    file handles (which also lock run dirs on Windows).

    Args:
        path: Log file destination; parent directories are created.
    """
    global _file_handler
    _configure_root()
    root = logging.getLogger("pdsr")
    if _file_handler is not None:
        root.removeHandler(_file_handler)
        _file_handler.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    root.addHandler(handler)
    _file_handler = handler
