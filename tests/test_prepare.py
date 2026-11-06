"""Tests for pdsr.data.prepare - discovery, transcripts, audio processing, safety."""

from pathlib import Path

import pytest
import soundfile as sf

from pdsr.data.prepare import TARGET_SR, discover, prepare, process_audio, stem_to_text
from pdsr.utils.io import read_json, read_jsonl
from tests.conftest import make_wav


def build_raw_tree(root: Path) -> Path:
    """Two sessions x two categories x three words, mixed formats."""
    raw = root / "audios"
    for session in (1, 2):
        make_wav(raw / str(session) / "numbers" / f"one_{session:02d}.wav", sr=16_000)
        make_wav(raw / str(session) / "numbers" / f"two_{session:02d}.wav", sr=44_100)
        make_wav(raw / str(session) / "numbers" / f"three_{session:02d}.wav", sr=44_100, channels=2)
        make_wav(raw / str(session) / "time" / f"now_{session:02d}.wav", sr=16_000)
        make_wav(raw / str(session) / "time" / f"later_{session:02d}.wav", sr=16_000)
        make_wav(raw / str(session) / "time" / f"today_{session:02d}.wav", sr=22_050)
    return raw


class TestStemToText:
    def test_plain(self) -> None:
        assert stem_to_text("laptop") == "laptop"

    def test_take_suffix_stripped(self) -> None:
        assert stem_to_text("laptop_01") == "laptop"
        assert stem_to_text("week_014") == "week"

    def test_whitespace_trimmed(self) -> None:
        assert stem_to_text("now_04 ") == "now"

    def test_lowercased(self) -> None:
        assert stem_to_text("Laptop_01") == "laptop"

    def test_multiword_future(self) -> None:
        assert stem_to_text("thank_you_01") == "thank you"

    def test_garbage_raises(self) -> None:
        with pytest.raises(ValueError):
            stem_to_text("123")
        with pytest.raises(ValueError):
            stem_to_text("")


class TestDiscover:
    def test_finds_all(self, tmp_path: Path) -> None:
        raw = build_raw_tree(tmp_path)
        recs = discover(raw)
        assert len(recs) == 12
        assert {r.session for r in recs} == {1, 2}
        assert {r.category for r in recs} == {"numbers", "time"}

    def test_accepts_parent_of_audios(self, tmp_path: Path) -> None:
        build_raw_tree(tmp_path)
        assert len(discover(tmp_path)) == 12

    def test_unknown_category_fails_loudly(self, tmp_path: Path) -> None:
        raw = build_raw_tree(tmp_path)
        make_wav(raw / "1" / "colors" / "red_01.wav")
        with pytest.raises(ValueError, match="colors"):
            discover(raw)

    def test_sentence_layout(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw_sentences"
        make_wav(raw / "1" / "two_words" / "thirsty_now_01.wav")
        make_wav(raw / "2" / "five_words" / "clean_keyboard_and_mouse_please_02.wav")
        recs = discover(raw)
        assert {r.category for r in recs} == {"two_words", "five_words"}
        assert {r.text for r in recs} == {"thirsty now", "clean keyboard and mouse please"}

    def test_empty_dir_raises(self, tmp_path: Path) -> None:
        (tmp_path / "empty").mkdir()
        with pytest.raises(FileNotFoundError):
            discover(tmp_path / "empty")


class TestProcessAudio:
    def test_resamples_to_16k_mono(self, tmp_path: Path) -> None:
        p = make_wav(tmp_path / "x.wav", sr=44_100, channels=2)
        processed = process_audio(p)
        assert processed.resampled_from == 44_100
        assert processed.downmixed is True
        assert processed.samples.ndim == 1

    def test_trims_silence_keeps_pad(self, tmp_path: Path) -> None:
        p = make_wav(
            tmp_path / "x.wav",
            duration_s=1.0,
            leading_silence_s=1.0,
            trailing_silence_s=1.0,
        )
        processed = process_audio(p)
        assert processed.duration_pretrim_s == pytest.approx(3.0, abs=0.01)
        # 1 s tone + 200 ms pad per side (+ up to one 128-sample hop of slack)
        assert processed.duration_s == pytest.approx(1.4, abs=0.05)
        assert processed.duration_s >= 1.4 - 0.01  # pad must never cut into the tone

    def test_internal_pauses_preserved(self, tmp_path: Path) -> None:
        import numpy as np

        sr = 16_000
        tone = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, sr // 2)).astype("float32")
        gap = np.zeros(sr, dtype="float32")  # 1 s silent block *inside* the utterance
        signal = np.concatenate([tone, gap, tone])
        p = tmp_path / "block.wav"
        sf.write(p, signal, sr, subtype="PCM_16")
        processed = process_audio(p)
        # The internal gap must survive: duration stays ~2 s, not ~1 s
        assert processed.duration_s == pytest.approx(2.0, abs=0.05)

    def test_fully_silent_kept(self, tmp_path: Path) -> None:
        import numpy as np

        p = tmp_path / "silent.wav"
        sf.write(p, np.zeros(16_000, dtype="float32"), 16_000, subtype="PCM_16")
        processed = process_audio(p)
        assert processed.duration_s > 0


class TestPrepare:
    def test_end_to_end(self, tmp_path: Path) -> None:
        raw = build_raw_tree(tmp_path)
        out = tmp_path / "processed"
        hashes = prepare(raw, out)

        rows = []
        for split in ("train", "dev", "test"):
            manifest = out / split / "manifest.jsonl"
            assert manifest.exists()
            for row in read_jsonl(manifest):
                rows.append((split, row))
                wav = out / split / row["audio_path"]
                assert wav.exists()
                info = sf.info(wav)
                assert info.samplerate == TARGET_SR
                assert info.channels == 1
                assert info.subtype == "PCM_16"
        assert len(rows) == 12
        assert hashes["n_total"] == 12
        assert (out / "split_hashes.json").exists()

        report = read_json(out / "resample_report.json")
        assert len(report["converted"]) == 6  # 2x(44.1k + 44.1k stereo + 22.05k)

    def test_manifest_schema(self, tmp_path: Path) -> None:
        raw = build_raw_tree(tmp_path)
        out = tmp_path / "processed"
        prepare(raw, out)
        # tiny 3-file groups all land in train by quota; read that manifest
        row = read_jsonl(out / "train" / "manifest.jsonl")[0]
        for key in (
            "audio_path",
            "text",
            "text_raw",
            "category",
            "session",
            "duration_s",
            "duration_pretrim_s",
            "sha1",
        ):
            assert key in row

    def test_deterministic_across_runs(self, tmp_path: Path) -> None:
        raw = build_raw_tree(tmp_path)
        h1 = prepare(raw, tmp_path / "p1")
        h2 = prepare(raw, tmp_path / "p2")
        assert h1["assignment_sha1"] == h2["assignment_sha1"]

    def test_refuses_overwrite_without_force(self, tmp_path: Path) -> None:
        raw = build_raw_tree(tmp_path)
        out = tmp_path / "processed"
        prepare(raw, out)
        with pytest.raises(FileExistsError):
            prepare(raw, out)
        prepare(raw, out, force=True)  # must succeed

    def test_raw_dir_untouched(self, tmp_path: Path) -> None:
        raw = build_raw_tree(tmp_path)
        before = {p: p.stat().st_mtime_ns for p in raw.rglob("*.wav")}
        prepare(raw, tmp_path / "processed")
        after = {p: p.stat().st_mtime_ns for p in raw.rglob("*.wav")}
        assert before == after

    def test_out_inside_raw_rejected(self, tmp_path: Path) -> None:
        raw = build_raw_tree(tmp_path)
        with pytest.raises(ValueError):
            prepare(raw, raw / "processed")
