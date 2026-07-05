"""Deterministic, stratified train/dev/test assignment (01_DATA.md §6).

Every file is keyed by ``(session, category, filename)``. Within each
(session, category) group, files are ordered by a stable SHA-1 hash and
quotas of 80/10/10 are allocated by largest remainder. No RNG is involved:
the same raw files always produce the same split, and adding files to one
group never disturbs any other group.
"""

import hashlib
from dataclasses import dataclass
from typing import Literal

TRAIN_FRACTION = 0.8
DEV_FRACTION = 0.1
TEST_FRACTION = 0.1

Split = Literal["train", "dev", "test"]


@dataclass(frozen=True)
class SplitItem:
    """Identity of one raw recording for split purposes."""

    session: int
    category: str
    filename: str

    @property
    def key(self) -> str:
        return f"{self.session}|{self.category}|{self.filename}"


def _stable_hash(key: str) -> int:
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:16], 16)


def _group_quotas(n: int) -> tuple[int, int, int]:
    """Largest-remainder allocation of n items to train/dev/test."""
    exact = (n * TRAIN_FRACTION, n * DEV_FRACTION, n * TEST_FRACTION)
    floors = [int(x) for x in exact]
    remainders = [x - f for x, f in zip(exact, floors, strict=True)]
    leftover = n - sum(floors)
    # Distribute leftovers to the largest remainders; ties resolved in the
    # fixed order dev, test, train so small groups still get eval items.
    order = sorted(range(3), key=lambda i: (-remainders[i], [2, 0, 1][i]))
    for i in order[:leftover]:
        floors[i] += 1
    return floors[0], floors[1], floors[2]


def assign_splits(items: list[SplitItem]) -> dict[str, Split]:
    """Assign every item to train/dev/test.

    Args:
        items: All recordings discovered under the raw directory.

    Returns:
        Mapping from ``item.key`` to its split name.
    """
    groups: dict[tuple[int, str], list[SplitItem]] = {}
    for item in items:
        groups.setdefault((item.session, item.category), []).append(item)

    assignment: dict[str, Split] = {}
    for _, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda i: (_stable_hash(i.key), i.filename))
        n_train, n_dev, _ = _group_quotas(len(ordered))
        for idx, item in enumerate(ordered):
            if idx < n_train:
                assignment[item.key] = "train"
            elif idx < n_train + n_dev:
                assignment[item.key] = "dev"
            else:
                assignment[item.key] = "test"
    return assignment


def compute_split_hashes(assignment: dict[str, Split]) -> dict:
    """Summarize an assignment for ``split_hashes.json`` (01_DATA.md §6).

    The ``assignment_sha1`` fingerprints the exact file-to-split mapping so a
    reviewer can verify two runs used identical splits.
    """
    lines = sorted(f"{k} -> {v}" for k, v in assignment.items())
    digest = hashlib.sha1("\n".join(lines).encode("utf-8")).hexdigest()
    return {
        "algorithm": (
            "group-quota largest-remainder 80/10/10 over sha1(session|category|filename)"
        ),
        "n_total": len(assignment),
        "n_train": sum(1 for s in assignment.values() if s == "train"),
        "n_dev": sum(1 for s in assignment.values() if s == "dev"),
        "n_test": sum(1 for s in assignment.values() if s == "test"),
        "assignment_sha1": digest,
    }
