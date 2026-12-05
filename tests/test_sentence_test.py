"""Tests for the pure parts of the sentence test pass (analysis/sentences/sentence_test.py)."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "sentences"))

import sentence_test as st  # noqa: E402

TEXTS = ["no thanks", "please stop music now", "sit chair"]


class TestPickPhrase:
    def test_v1_takes_the_highest_sum(self) -> None:
        sums, counts = np.array([-3.0, -5.0, -4.0]), np.array([3, 6, 3])
        assert st.pick_phrase(sums, counts, TEXTS, "V1") == "no thanks"

    def test_v2_divides_by_the_tokens(self) -> None:
        sums, counts = np.array([-3.0, -5.0, -4.0]), np.array([3, 6, 3])
        assert st.pick_phrase(sums, counts, TEXTS, "V2") == "please stop music now"

    def test_tie_keeps_list_order(self) -> None:
        sums, counts = np.array([-2.0, -2.0, -2.0]), np.array([2, 2, 2])
        assert st.pick_phrase(sums, counts, TEXTS, "V1") == "no thanks"


class TestVariantRule:
    def test_more_right_wins(self) -> None:
        assert st.choose_variant({"V1": 20, "V2": 22}) == "V2"
        assert st.choose_variant({"V1": 22, "V2": 20}) == "V1"

    def test_tie_keeps_v1(self) -> None:
        assert st.choose_variant({"V1": 21, "V2": 21}) == "V1"


class TestStats:
    def test_mcnemar(self) -> None:
        assert st.mcnemar(0, 0) == 1.0
        assert abs(st.mcnemar(3, 0) - 0.25) < 1e-12

    def test_bootstrap_is_deterministic_and_brackets_the_wer(self) -> None:
        refs = ["a b", "c d e", "f g", "h i j k"] * 5
        hyps = ["a b", "c x e", "f", "h i j k"] * 5
        lo, hi = st.bootstrap_wer(refs, hyps, 2000, 7)
        assert (lo, hi) == st.bootstrap_wer(refs, hyps, 2000, 7)
        assert lo <= 100 * 10 / 55 <= hi

    def test_refuses_audio_outside_the_test_partition(self) -> None:
        import pytest

        with pytest.raises(SystemExit):
            st.test_path(ROOT / "data" / "processed_sentences" / "dev" / "x.wav")
