"""Small IO helpers shared across the pipeline."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

from pdsr.utils.logging import get_logger

logger = get_logger(__name__)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-Lines file into a list of dicts."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dicts as one JSON object per line (UTF-8, LF)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a dict (empty file -> empty dict)."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    """Write a dict as YAML, preserving key order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write a dict as pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file into a dict."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sha1_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-1 hex digest of a file's bytes."""
    h = hashlib.sha1()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def get_git_sha(repo_root: Path | None = None) -> str:
    """Return the current git commit SHA, with ``-dirty`` appended if the tree has changes.

    Returns ``"unknown"`` (with a warning) when git is unavailable, so a
    training run never dies over provenance metadata.
    """
    cwd = repo_root or Path.cwd()
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if dirty:
            logger.warning("git working tree is dirty; recording SHA as %s-dirty", sha[:12])
            return f"{sha}-dirty"
        return sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("git not available; recording git SHA as 'unknown'")
        return "unknown"
