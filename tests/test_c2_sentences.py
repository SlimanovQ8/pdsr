"""Tests for the pure parts of Contribution 2 on sentences.

The module under test is analysis/sentences/c2_sentences.py.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "sentences"))

import c2_sentences as c2  # noqa: E402


class TestMeanF1:
    times = np.array([0.10, 0.11, 0.12, 0.13, 0.50])
    f1 = np.array([400.0, np.nan, 500.0, 600.0, 900.0])

    def test_whole_recording_skips_missing_frames(self) -> None:
        assert c2.mean_f1(self.times, self.f1) == (600.0, 4)

    def test_interval_is_half_open(self) -> None:
        assert c2.mean_f1(self.times, self.f1, 0.10, 0.13) == (450.0, 2)

    def test_no_voiced_frame_is_missing(self) -> None:
        assert c2.mean_f1(self.times, self.f1, 0.2, 0.4) == (None, 0)
        assert c2.mean_f1(np.array([]), np.array([])) == (None, 0)


class TestPositionOutputs:
    def test_every_type_gets_an_output(self) -> None:
        r = {"text": "big screen please now", "status": ["S", "D", "C", "S"],
             "substitutions": [{"ref_idx": 3, "token": "no"}], "deletions": [],
             "merges": [{"ref_idx": [0, 1], "token": "bigscreen"}], "splits": []}
        expected = [("W", "bigscreen"), ("W", "bigscreen"), ("C", "please"), ("W", "no")]
        assert c2.position_outputs(r) == expected

    def test_deletion_is_the_empty_output(self) -> None:
        r = {"text": "yes sure", "status": ["D", "D"], "substitutions": [],
             "deletions": [{"ref_idx": 0, "ref": "yes"}, {"ref_idx": 1, "ref": "sure"}],
             "merges": [], "splits": []}
        assert c2.position_outputs(r) == [("W", ""), ("W", "")]


class TestExpectedF1:
    def test_mean_of_reference_vowels(self) -> None:
        # "big" has one vowel, IH (427 Hz in Hillenbrand et al., men)
        assert c2.expected_f1("big") == 427.0
