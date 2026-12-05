"""Tests for the sentence model's data: the random-order deal, the join and the choice rule."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "sentences"))

import build_sentence_model_data as data  # noqa: E402
import sentence_decoder_real_dev as real_dev  # noqa: E402
import sentence_dev as dev  # noqa: E402
import sentence_model_dev as model_dev  # noqa: E402


def word_clip(seconds: float = 0.5, pad: float = 0.2) -> np.ndarray:
    """A tone with quiet background sound on both sides."""
    rng = np.random.default_rng(0)
    n, p = int(seconds * dev.SR), int(pad * dev.SR)
    tone = 0.5 * np.sin(2 * np.pi * 220 * np.arange(n) / dev.SR)
    noise = 1e-4 * rng.standard_normal(n + 2 * p)
    noise[p : p + n] += tone
    return noise.astype(np.float32)


class TestLengths:
    def test_one_pass_through_the_training_recordings(self) -> None:
        assert sum(data.LENGTHS) == 592
        assert len(data.LENGTHS) == 177


WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight")
TEXTS = [w for w in WORDS for _ in range(3)]
LENGTHS = [2, 3, 4, 5, 2, 3, 5]


class TestDeal:
    def test_each_recording_used_once(self) -> None:
        examples = data.deal(TEXTS, LENGTHS, random.Random(1), set())
        assert sorted(i for e in examples for i in e) == list(range(len(TEXTS)))
        assert [len(e) for e in examples] == LENGTHS

    def test_no_word_repeated_within_an_example(self) -> None:
        for seed in range(20):
            for e in data.deal(TEXTS, LENGTHS, random.Random(seed), set()):
                words = [TEXTS[i] for i in e]
                assert len(set(words)) == len(words)

    def test_deterministic(self) -> None:
        a = data.deal(TEXTS, LENGTHS, random.Random(7), set())
        b = data.deal(TEXTS, LENGTHS, random.Random(7), set())
        assert a == b

    def test_banned_text_never_returned(self) -> None:
        texts = ["one", "two", "three", "four"]
        banned = {"one two"}
        for seed in range(30):
            for e in data.deal(texts, [2, 2], random.Random(seed), banned):
                assert " ".join(texts[i] for i in e) != "one two"

    def test_wrong_slot_count_fails(self) -> None:
        with pytest.raises(AssertionError):
            data.deal(["one", "two"], [3], random.Random(1), set())


class TestJoin:
    def test_gaps_and_ends(self) -> None:
        clips = [word_clip(), word_clip(), word_clip()]
        y, actual = dev.join(clips, [0.1, 0.3])
        assert actual == pytest.approx([0.1, 0.3], abs=0.03)
        # three words of 0.5 s, two gaps, and the 0.2 s kept at each end
        assert len(y) / dev.SR == pytest.approx(1.5 + 0.4 + 0.4, abs=0.1)

    def test_gap_limited_by_padding(self) -> None:
        clips = [word_clip(pad=0.05), word_clip(pad=0.05)]
        _, actual = dev.join(clips, [0.4])
        assert actual[0] <= 0.12


class TestRule:
    def test_better_and_not_worse_uses_the_examples(self) -> None:
        assert model_dev.use_examples(30.0, 25.0, 10, 10, 8, 8)

    def test_margin_allowed(self) -> None:
        assert model_dev.use_examples(30.0, 25.0, 10, 13, 8, 11)

    def test_real_sentences_worse_keeps_plain(self) -> None:
        assert not model_dev.use_examples(30.0, 25.0, 10, 14, 8, 8)

    def test_real_words_worse_keeps_plain(self) -> None:
        assert not model_dev.use_examples(30.0, 25.0, 10, 10, 8, 12)

    def test_tie_on_joined_keeps_plain(self) -> None:
        assert not model_dev.use_examples(30.0, 30.0, 10, 5, 8, 4)


def pick(errors: tuple[int, int, int], joined: tuple[float, float, float]) -> str:
    """The rule on (D1, free, D2) values."""
    names = ("d1", "free", "d2")
    real_errors = dict(zip(names, errors, strict=True))
    return real_dev.pick(real_errors, dict(zip(names, joined, strict=True)))


class TestDecoderRule:
    def test_lowest_joined_among_the_close_ones(self) -> None:
        assert pick((12, 10, 11), (9.0, 8.0, 20.0)) == "free"

    def test_far_on_real_sentences_is_out_even_if_best_joined(self) -> None:
        assert pick((14, 10, 11), (5.0, 8.0, 20.0)) == "free"

    def test_margin_is_inclusive(self) -> None:
        assert pick((13, 10, 20), (5.0, 8.0, 1.0)) == "d1"

    def test_tie_prefers_d1_then_free(self) -> None:
        assert pick((10, 10, 10), (8.0, 8.0, 8.0)) == "d1"
        assert pick((20, 10, 10), (1.0, 8.0, 8.0)) == "free"
