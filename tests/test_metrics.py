"""Tests for pdsr.metrics — hand-crafted pairs with known values (04_PIPELINE.md §8)."""

import numpy as np
import pytest

from pdsr.metrics.rtf import rtf
from pdsr.metrics.semantic import cosine_similarities
from pdsr.metrics.wer_cer import cer, normalize_text, wer, wer_per_sample


class TestNormalize:
    def test_lowercase_and_punctuation(self) -> None:
        assert normalize_text("Meeting.") == "meeting"
        assert normalize_text("Hello,  World!") == "hello world"

    def test_whitespace_collapsed(self) -> None:
        assert normalize_text("  a   b  ") == "a b"


class TestWer:
    def test_perfect(self) -> None:
        assert wer(["laptop"], ["laptop"]) == 0.0

    def test_all_wrong(self) -> None:
        assert wer(["laptop"], ["keyboard"]) == 100.0

    def test_half_wrong(self) -> None:
        # 1 substitution over 2 reference words
        assert wer(["hello world"], ["hello word"]) == pytest.approx(50.0)

    def test_case_and_punct_ignored(self) -> None:
        assert wer(["Laptop."], ["laptop"]) == 0.0

    def test_corpus_level_weighting(self) -> None:
        # 3 ref words total, 1 error -> 33.3 %, not mean-of-per-sample 25 %
        refs = ["one two", "three"]
        hyps = ["one two", "four"]
        assert wer(refs, hyps) == pytest.approx(100 / 3)

    def test_empty_hypothesis_is_deletion(self) -> None:
        assert wer(["laptop"], [""]) == 100.0

    def test_empty_reference_raises(self) -> None:
        with pytest.raises(ValueError):
            wer([""], ["laptop"])

    def test_per_sample(self) -> None:
        assert wer_per_sample("hello world", "hello word") == pytest.approx(50.0)


class TestCer:
    def test_perfect(self) -> None:
        assert cer(["laptop"], ["laptop"]) == 0.0

    def test_known_value(self) -> None:
        # ref "abcd" vs hyp "abed": 1 substitution over 4 chars = 25 %
        assert cer(["abcd"], ["abed"]) == pytest.approx(25.0)

    def test_insertion(self) -> None:
        # "cat" -> "cart": 1 insertion over 3 ref chars
        assert cer(["cat"], ["cart"]) == pytest.approx(100 / 3)


class TestRtf:
    def test_basic(self) -> None:
        assert rtf([0.5], [2.0]) == pytest.approx(0.25)

    def test_mean_of_ratios(self) -> None:
        # (0.5/1.0 + 3.0/2.0) / 2 = 1.0
        assert rtf([0.5, 3.0], [1.0, 2.0]) == pytest.approx(1.0)

    def test_zero_duration_raises(self) -> None:
        with pytest.raises(ValueError):
            rtf([0.5], [0.0])

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            rtf([0.5], [1.0, 2.0])


class TestCosine:
    def test_identical_vectors(self) -> None:
        a = np.array([[1.0, 2.0, 3.0]])
        assert cosine_similarities(a, a)[0] == pytest.approx(1.0)

    def test_orthogonal_vectors(self) -> None:
        a = np.array([[1.0, 0.0]])
        b = np.array([[0.0, 1.0]])
        assert cosine_similarities(a, b)[0] == pytest.approx(0.0)


@pytest.mark.slow
class TestSemanticScore:
    """Downloads the MiniLM model (~90 MB); run with `pytest -m slow`."""

    def test_identical_texts(self) -> None:
        from pdsr.metrics.semantic import semantic_score

        assert semantic_score(["laptop"], ["laptop"]) == pytest.approx(1.0, abs=1e-3)

    def test_related_beats_unrelated(self) -> None:
        from pdsr.metrics.semantic import semantic_score

        related = semantic_score(["laptop"], ["computer"])
        unrelated = semantic_score(["laptop"], ["banana"])
        assert related > unrelated

    def test_empty_hypothesis_scores_zero(self) -> None:
        from pdsr.metrics.semantic import semantic_score

        assert semantic_score(["laptop"], [""]) == pytest.approx(0.0)
