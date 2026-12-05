"""Tests for the text preparation and error types of Contribution 1 on sentences.

The module under test is analysis/sentences/c1_sentences.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "sentences"))

import c1_sentences as c1  # noqa: E402


class TestPrepare:
    def test_vocabulary_digits_become_words(self) -> None:
        assert c1.prepare("Print 3 files and save.") == ("print three files and save", 1)

    def test_hyphen_and_ordinal(self) -> None:
        assert c1.prepare("8-hour sleep, 1st.") == ("eight hour sleep first", 2)

    def test_other_digits_are_removed_as_in_chapter_5(self) -> None:
        assert c1.prepare("35 minutes") == ("minutes", 0)

    def test_case_and_punctuation(self) -> None:
        assert c1.prepare("YES, SURE!") == ("yes sure", 0)


class TestClassify:
    def test_all_correct(self) -> None:
        c = c1.classify(["yes", "sure"], ["yes", "sure"])
        assert c["correct"] == 2 and not (c["substitutions"] or c["deletions"] or c["insertions"])

    def test_empty_hypothesis_is_all_deletions(self) -> None:
        c = c1.classify(["yes", "sure"], [])
        assert [d["ref"] for d in c["deletions"]] == ["yes", "sure"]

    def test_merge(self) -> None:
        c = c1.classify(["big", "screen", "please"], ["bigscreen", "please"])
        merge = {"ref_idx": [0, 1], "ref": ["big", "screen"], "token": "bigscreen", "dist": 0.0}
        assert c["merges"] == [merge]
        assert c["correct"] == 1 and not (c["substitutions"] or c["deletions"])

    def test_split(self) -> None:
        c = c1.classify(["bathroom", "floor"], ["bath", "room", "floor"])
        split = {"ref_idx": [0], "ref": "bathroom", "tokens": ["bath", "room"], "dist": 0.0}
        assert c["splits"] == [split]
        assert c["correct"] == 1 and not (c["substitutions"] or c["insertions"])

    def test_boundary_shift(self) -> None:
        c = c1.classify(["yes", "now"], ["yes", "snow"])
        (s,) = c["substitutions"]
        assert s["true"] == "now" and s["token"] == "snow" and s["boundary_shift"]

    def test_plain_substitution_is_not_a_boundary_shift(self) -> None:
        c = c1.classify(["yes", "sure"], ["yes", "chair"])
        (s,) = c["substitutions"]
        assert not s["boundary_shift"]

    def test_far_token_is_not_a_merge(self) -> None:
        c = c1.classify(["big", "screen"], ["table"])
        assert not c["merges"] and len(c["substitutions"]) == 1 and len(c["deletions"]) == 1


class TestTargets:
    def test_exact_vocabulary_word_is_its_own_first_target(self) -> None:
        assert c1.targets("now")[0] == "now"

    def test_graph_match_ignores_the_true_word(self) -> None:
        edges = {"now": {"no"}}
        assert c1.matches("now", ("now", "no"), edges)
        assert not c1.matches("now", ("now",), edges)
