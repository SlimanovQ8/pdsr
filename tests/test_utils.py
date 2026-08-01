"""Tests for pdsr.utils - seeding determinism and IO round-trips."""

import random
from pathlib import Path

import numpy as np
import pytest

from pdsr.utils.io import (
    get_git_sha,
    read_json,
    read_jsonl,
    read_yaml,
    sha1_file,
    write_json,
    write_jsonl,
    write_yaml,
)
from pdsr.utils.seeding import set_all_seeds


def test_set_all_seeds_python_and_numpy() -> None:
    set_all_seeds(1337)
    a = (random.random(), np.random.rand())
    set_all_seeds(1337)
    b = (random.random(), np.random.rand())
    assert a == b


def test_set_all_seeds_torch() -> None:
    torch = pytest.importorskip("torch")
    set_all_seeds(42)
    a = torch.rand(4)
    set_all_seeds(42)
    b = torch.rand(4)
    assert torch.equal(a, b)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    rows = [{"a": 1, "text": "hello"}, {"a": 2, "text": "wörld"}]
    p = tmp_path / "x.jsonl"
    write_jsonl(p, rows)
    assert read_jsonl(p) == rows


def test_yaml_roundtrip(tmp_path: Path) -> None:
    data = {"run_id": "x", "train": {"lr": 1e-4, "epochs": 3}}
    p = tmp_path / "c.yaml"
    write_yaml(p, data)
    assert read_yaml(p) == data


def test_json_roundtrip(tmp_path: Path) -> None:
    data = {"wer": 14.6, "nested": {"seed": 1337}}
    p = tmp_path / "m.json"
    write_json(p, data)
    assert read_json(p) == data


def test_sha1_known_value(tmp_path: Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    # sha1("abc") is a fixed reference value
    assert sha1_file(p) == "a9993e364706816aba3e25717850c26c9cd0d89d"


def test_git_sha_in_repo() -> None:
    sha = get_git_sha(Path(__file__).resolve().parents[1])
    assert sha == "unknown" or len(sha.split("-")[0]) == 40


def test_git_sha_outside_repo(tmp_path: Path) -> None:
    # tmp_path is not a git repo; must degrade to "unknown", never raise
    assert get_git_sha(tmp_path) == "unknown"
