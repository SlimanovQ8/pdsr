"""Tests for pdsr.data.splits — determinism and stratification."""

import random

from pdsr.data.splits import SplitItem, assign_splits, compute_split_hashes

CATEGORIES = [
    "actions_or_verbs",
    "basic_needs",
    "descriptors",
    "directions_and_locations",
    "greetings_and_social",
    "numbers",
    "questions_and_connectors",
    "technology_and_devices",
    "time",
]


def synthetic_items(words_per_category: int = 21, sessions: int = 4) -> list[SplitItem]:
    items = []
    for session in range(1, sessions + 1):
        for cat in CATEGORIES:
            for w in range(words_per_category):
                items.append(
                    SplitItem(
                        session=session,
                        category=cat,
                        filename=f"word{w:03d}_{session:02d}.wav",
                    )
                )
    return items


def test_same_input_same_split() -> None:
    items = synthetic_items()
    a = assign_splits(items)
    b = assign_splits(items)
    assert a == b


def test_input_order_does_not_matter() -> None:
    items = synthetic_items()
    shuffled = items.copy()
    random.Random(0).shuffle(shuffled)
    assert assign_splits(items) == assign_splits(shuffled)


def test_all_items_assigned_exactly_once() -> None:
    items = synthetic_items()
    assignment = assign_splits(items)
    assert len(assignment) == len(items)
    assert set(assignment.values()) == {"train", "dev", "test"}


def test_proportions_close_to_80_10_10() -> None:
    items = synthetic_items()
    assignment = assign_splits(items)
    n = len(items)
    train = sum(1 for s in assignment.values() if s == "train")
    dev = sum(1 for s in assignment.values() if s == "dev")
    test = sum(1 for s in assignment.values() if s == "test")
    assert abs(train / n - 0.8) < 0.02
    assert abs(dev / n - 0.1) < 0.02
    assert abs(test / n - 0.1) < 0.02


def test_stratified_every_group_hits_all_splits() -> None:
    # 21 words per (session, category) group is enough for >=1 dev and >=1 test
    items = synthetic_items()
    assignment = assign_splits(items)
    for session in range(1, 5):
        for cat in CATEGORIES:
            group_splits = {
                assignment[item.key]
                for item in items
                if item.session == session and item.category == cat
            }
            assert group_splits == {"train", "dev", "test"}, (session, cat)


def test_adding_file_does_not_disturb_other_groups() -> None:
    items = synthetic_items()
    base = assign_splits(items)
    extra = SplitItem(session=1, category="numbers", filename="zillion_01.wav")
    grown = assign_splits([*items, extra])
    unchanged = [i for i in items if not (i.session == 1 and i.category == "numbers")]
    for item in unchanged:
        assert base[item.key] == grown[item.key]


def test_tiny_group_still_valid() -> None:
    # A group smaller than 10 cannot have all three splits; must not crash
    items = [SplitItem(session=1, category="numbers", filename=f"w{i}.wav") for i in range(3)]
    assignment = assign_splits(items)
    assert len(assignment) == 3


def test_split_hashes_stable() -> None:
    items = synthetic_items()
    h1 = compute_split_hashes(assign_splits(items))
    h2 = compute_split_hashes(assign_splits(items))
    assert h1 == h2
    assert h1["assignment_sha1"]
    assert h1["n_train"] > h1["n_dev"] > 0
