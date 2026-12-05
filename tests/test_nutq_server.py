"""Nutq recognition server: decision rules and the HTTP contract (no model load)."""

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nutq_server import server as ns


def beams(*texts: str, score: float = -0.02) -> list[dict]:
    return [{"text": t, "score": score} for t in texts]


def test_confident_vocabulary_word_is_strong():
    out = ns.decide(beams(*["Water."] * 5))
    assert out["kind"] == "strong"
    assert out["word"] == "water"
    assert out["alternatives"] == []


def test_low_logprob_asks_for_confirmation():
    out = ns.decide(beams(*["Water."] * 5, score=-0.4))
    assert out["kind"] == "unsure"
    assert out["word"] == "water"
    assert len(out["alternatives"]) == 3
    assert "water" not in out["alternatives"]
    assert set(out["alternatives"]) <= set(ns.rr.VOCAB)


def test_near_miss_is_projected_onto_the_vocabulary():
    out = ns.decide(beams(*["Waters"] * 5))
    assert out["kind"] == "unsure"  # heard text is not itself a vocabulary word
    assert out["word"] in ns.rr.VOCAB


def test_empty_or_far_hypothesis_is_didnt_catch():
    assert ns.decide(beams(*[""] * 5))["kind"] == "didntCatch"
    far = "the quick brown fox jumps over the lazy dog"
    assert ns.decide(beams(*[far] * 5))["kind"] == "didntCatch"


@pytest.mark.parametrize(
    "bs",
    [
        beams("Water."),
        beams("waiter", "water", "what are", "later", "wader"),
        [{"text": "help", "score": -0.1}, {"text": "hell", "score": -0.9}],
    ],
)
def test_rank_vocab_top_equals_frozen_reranker(bs):
    assert ns.rank_vocab(bs)[0][0] == ns.rr.rerank(bs, ns.GAMMA)["word"]


def test_rank_vocab_equals_frozen_reranker_on_dev_beams():
    path = ROOT / "runs" / ns.DEFAULT_RUN / "beams_dev.jsonl"
    if not path.exists():
        pytest.skip("dev beams not exported on this machine")
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    for r in rows:
        assert ns.rank_vocab(r["beams"])[0][0] == ns.rr.rerank(r["beams"], ns.GAMMA)["word"]


def test_silence_gate_and_peak_normalisation():
    rng = np.random.default_rng(0)
    hiss = (rng.standard_normal(ns.SR) * 1e-4).astype(np.float32)  # ~-80 dBFS
    assert ns.loudest_frame_dbfs(hiss) < ns.SILENCE_DBFS
    t = np.arange(ns.SR) / ns.SR
    tone = (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)  # ~-29 dBFS
    assert ns.loudest_frame_dbfs(tone) > ns.SILENCE_DBFS
    assert np.abs(ns.peak_normalise(tone)).max() == pytest.approx(ns.TARGET_PEAK, rel=1e-5)
    assert ns.loudest_frame_dbfs(np.zeros(0, dtype=np.float32)) < ns.SILENCE_DBFS


class FakeEngine:
    run = "fake_run"
    device = "cpu"
    sentence_design = "D1"
    sentence_config_sha1 = "abc"
    sentence_run = "fake_sentence_run"

    def __init__(self):
        self.received = []
        self.rest_calls = 0
        self.phrases = ["no thanks", "water please", "sit chair"]

    def sentence_answer(self, wav: bytes):
        self.received.append(wav)
        answer = {
            "kind": "sentence",
            "design": "D1",
            "text": "water please",
            "words": ["water", "please"],
            "level_dbfs": -12.0,
        }

        def rest():
            self.rest_calls += 1
            return {
                "free": "water",
                "outputs": {"D1": "water please", "D2": "water"},
                "ms_parts": {"free": 300, "D1": 900, "D2": 400},
            }

        return answer, rest

    def transcribe_wav(self, wav: bytes) -> dict:
        self.received.append(wav)
        return {"kind": "strong", "word": "water", "alternatives": [], "heard": "water"}

    def phrase_wav(self, wav: bytes) -> dict:
        self.received.append(wav)
        return {
            "kind": "phrase",
            "text": "water please",
            "alternatives": ["no thanks", "sit chair"],
            "level_dbfs": -12.0,
        }


@pytest.fixture
def served(tmp_path):
    engine = FakeEngine()
    engine.log_dir = tmp_path / "live"
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ns.make_handler(engine, log_dir=engine.log_dir))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", engine
    finally:
        srv.shutdown()
        srv.server_close()


def post_sentence(base, headers, data=b"RIFF-fake-wav"):
    req = urllib.request.Request(f"{base}/sentence", data=data, method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.load(resp)


def log_lines(path, n, timeout=5.0):
    """The log is written after the reply, so wait for its n-th line."""
    import time

    end = time.time() + timeout
    while time.time() < end:
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) >= n:
                return lines
        time.sleep(0.02)
    raise AssertionError(f"{path} has fewer than {n} lines")


def test_sentence_logs_text_only_with_the_reference_from_the_fixed_list(served):
    base, engine = served
    out = post_sentence(base, {"X-Nutq-Session": "s1", "X-Nutq-Item": "S47"})
    assert out["text"] == "water please"
    assert out["reference"] == "water please"  # S47 in analysis/sentences/live_sentences.json
    assert "free" not in out  # the reply does not wait for free decoding
    lines = log_lines(engine.log_dir / "s1.jsonl", 1)
    rec = json.loads(lines[0])
    assert rec["item"] == "S47" and rec["mode"] == "test" and rec["retake"] is False
    assert rec["free"] == "water"
    assert rec["outputs"] == {"D1": "water please", "D2": "water"}
    assert rec["config_sha1"] == "abc"
    assert not any(isinstance(v, (bytes, bytearray)) for v in rec.values())
    assert "RIFF" not in lines[0]  # no audio in the log
    post_sentence(base, {"X-Nutq-Session": "s1", "X-Nutq-Item": "P1", "X-Nutq-Retake": "1"})
    rec2 = json.loads(log_lines(engine.log_dir / "s1.jsonl", 2)[1])
    assert rec2["mode"] == "practice" and rec2["retake"] is True


def test_sentence_without_session_is_not_logged(served):
    base, engine = served
    out = post_sentence(base, {})
    assert out["reference"] is None
    assert not engine.log_dir.exists()
    # plain sentence mode: the logging-only decoders do not run
    assert engine.rest_calls == 0


@pytest.mark.parametrize(
    "headers",
    [{"X-Nutq-Session": "../escape"}, {"X-Nutq-Session": "s1", "X-Nutq-Item": "S99"}],
)
def test_sentence_rejects_bad_session_and_unknown_items(served, headers):
    base, _ = served
    with pytest.raises(urllib.error.HTTPError) as e:
        post_sentence(base, headers)
    assert e.value.code == 400


def test_sentence_mode_waits_for_the_freeze(served):
    base, engine = served
    engine.sentence_design = None
    with pytest.raises(urllib.error.HTTPError) as e:
        post_sentence(base, {})
    assert e.value.code == 503


def test_http_health_and_transcribe(served):
    base, engine = served
    with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
        assert json.load(resp) == {
            "ok": True,
            "run": "fake_run",
            "device": "cpu",
            "vocab": 185,
            "sentences": "D1",
            "sentence_run": "fake_sentence_run",
            "phrases": 3,
        }

    req = urllib.request.Request(
        f"{base}/transcribe",
        data=b"RIFF-fake-wav",
        method="POST",
        headers={"Content-Type": "audio/wav"},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        out = json.load(resp)
    assert out["kind"] == "strong"
    assert out["word"] == "water"
    assert isinstance(out["ms"], int)
    assert engine.received == [b"RIFF-fake-wav"]


def test_http_rejects_empty_body_and_unknown_paths(served):
    base, _ = served
    empty = urllib.request.Request(f"{base}/transcribe", data=b"", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(empty, timeout=5)
    assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(f"{base}/nope", timeout=5)
    assert e.value.code == 404


def test_rank_phrases_orders_by_score_and_keeps_list_order_on_ties():
    phrases = ["a b", "c d", "e f", "g h", "i j"]
    best, alts = ns.rank_phrases(np.array([-5.0, -1.0, -3.0, -1.0, -9.0]), phrases)
    assert best == "c d"
    assert alts == ["g h", "e f", "a b"]
    assert ns.rank_phrases(np.array([-1.0, -2.0]), ["x", "y"], k=3) == ("x", ["y"])


def test_phrase_endpoint_returns_the_best_phrase_and_alternatives(served):
    base, engine = served
    req = urllib.request.Request(f"{base}/phrase", data=b"RIFF-fake-wav", method="POST")
    with urllib.request.urlopen(req, timeout=5) as resp:
        out = json.load(resp)
    assert out["kind"] == "phrase"
    assert out["text"] == "water please"
    assert out["alternatives"] == ["no thanks", "sit chair"]
    assert isinstance(out["ms"], int)
    assert not engine.log_dir.exists()  # the phrase mode logs nothing


def test_phrase_endpoint_waits_for_sentence_mode_and_needs_a_body(served):
    base, engine = served
    empty = urllib.request.Request(f"{base}/phrase", data=b"", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(empty, timeout=5)
    assert e.value.code == 400
    engine.sentence_design = None
    req = urllib.request.Request(f"{base}/phrase", data=b"RIFF-fake-wav", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=5)
    assert e.value.code == 503


def test_app_sentence_config_uses_the_sentence_model_with_its_own_d1_bonus():
    cfg, sha1 = ns.load_sentence_config()
    assert cfg is not None and len(sha1) == 40
    assert cfg["design"] == "D1"
    assert "sentences" in cfg["run"]
    assert ns.load_phrases() == [
        s["text"] for s in json.loads(ns.PHRASES.read_text(encoding="utf-8"))["sentences"]
    ]
    assert len(ns.load_phrases()) == 60
    dev = ns.SENTENCE_REPORTS / f"sentence_decoder_dev_results_{cfg['run']}.json"
    if not dev.exists():
        pytest.skip("development sequences not on this machine")
    assert ns.d1_bonus_for(cfg["run"]) == cfg["d1_bonus"]


def test_d1_bonus_needs_the_runs_development_sequences():
    with pytest.raises(SystemExit):
        ns.d1_bonus_for("no_such_run")
