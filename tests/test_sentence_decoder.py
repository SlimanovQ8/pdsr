"""Unit tests for the Phase 10 sentence decoders (analysis/sentences/sentence_decoder.py).

The model tests use whisper-tiny on the fixture tone, like tests/test_vocab_scoring.py: they
check the mechanics (token pieces, the shared cross-attention cache, chunking),
not recognition quality.
"""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "analysis" / "contribution1", ROOT / "analysis" / "sentences"):
    sys.path.insert(0, str(p))

import reranker as rr  # noqa: E402
import sentence_decoder as sd  # noqa: E402
import vocab_scoring as vs  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "tiny.wav"
VOCAB = list(rr.VOCAB)
SR = 16_000


@pytest.fixture(scope="module")
def medium_processor():
    pytest.importorskip("transformers")
    from transformers import WhisperProcessor

    return WhisperProcessor.from_pretrained(
        "openai/whisper-medium", language="en", task="transcribe"
    )


@pytest.fixture(scope="module")
def tiny():
    pytest.importorskip("torch")
    import soundfile as sf

    from pdsr.models.registry import ModelSpec
    from pdsr.models.whisper_peft import load_whisper

    spec = ModelSpec(key="whisper-tiny-test", hf_id="openai/whisper-tiny", family="whisper")
    model, processor = load_whisper(spec, "en", "transcribe")
    model = model.eval()
    wave, sr = sf.read(FIXTURE, dtype="float32")
    feats = processor.feature_extractor(
        [wave], sampling_rate=sr, return_tensors="pt"
    ).input_features
    return model, processor, feats


HYPS = [
    ("water",),
    ("please",),
    ("water", "please"),
    ("call", "doctor", "now"),
    ("bring", "water", "and", "food", "please"),
]


def test_token_pieces_equal_the_joined_string(medium_processor):
    tok = medium_processor.tokenizer

    class Stub(sd.SentenceScorer):
        def __init__(self):  # only the token tables, no model
            n = len(vs.prompt_ids(tok))
            self.prompt, self.eos = vs.prompt_ids(tok), tok.eos_token_id
            self.first = {w: tok(w).input_ids[n:-1] for w in VOCAB}
            self.later = {w: tok(" " + w).input_ids[n:-1] for w in VOCAB}

    s = Stub()
    rng = random.Random(0)
    samples = [(w,) for w in VOCAB] + [
        tuple(rng.sample(VOCAB, rng.randint(2, 6))) for _ in range(400)
    ]
    for words in samples:
        assert s.ids(words) == tok(" ".join(words)).input_ids, words
    # a one-word hypothesis is exactly the training label of that word (the frozen V1 sequence)
    assert s.ids(("water",)) == vs.label_ids(tok, ["water"])[0]


def test_shared_cache_equals_the_frozen_scorer(tiny):
    model, processor, feats = tiny
    scorer = sd.SentenceScorer(model, processor, feats, VOCAB)
    prefix, full = scorer(HYPS)
    n_prompt = len(scorer.prompt)
    seqs = [scorer.ids(h) for h in HYPS]
    ref_full, _ = vs.score_sequences(model, vs.encode(model, feats), seqs, n_prompt)
    ref_prefix, _ = vs.score_sequences(
        model, vs.encode(model, feats), [s[:-1] for s in seqs], n_prompt
    )
    np.testing.assert_allclose(full, ref_full, rtol=0, atol=1e-4)
    np.testing.assert_allclose(prefix, ref_prefix, rtol=0, atol=1e-4)


def test_chunking_does_not_change_scores(tiny):
    model, processor, feats = tiny
    big = sd.SentenceScorer(model, processor, feats, VOCAB, chunk=185)
    small = sd.SentenceScorer(model, processor, feats, VOCAB, chunk=2)
    for a, b in zip(big(HYPS), small(HYPS), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4)


def test_one_word_finished_score_is_the_v1_score(tiny):
    model, processor, feats = tiny
    words = VOCAB[:20]
    _, full = sd.SentenceScorer(model, processor, feats, words)([(w,) for w in words])
    v1, _ = vs.score_vocab(model, processor, feats, words)
    np.testing.assert_allclose(full, v1, rtol=0, atol=1e-4)


def fake_scorer(target, per_word=-1.0, end_bonus=0.0):
    """Prefix score: -1 per word, 0 for words matching the target in place.

    Ending costs 5 except at the target's length.
    """

    def score(hyps):
        prefix, full = [], []
        for h in hyps:
            p = sum(
                0.0 if i < len(target) and w == target[i] else per_word for i, w in enumerate(h)
            )
            prefix.append(p)
            full.append(p + (end_bonus if len(h) == len(target) else -5.0))
        return np.array(prefix), np.array(full)

    return score


def test_beam_search_finds_the_target_and_counts_hypotheses():
    words = ["a", "b", "c", "d", "e"]
    finished = sd.beam_search(fake_scorer(("b", "d", "a")), words, beam=2, max_words=4)
    assert len(finished) == len(words) + 3 * 2 * len(words)
    assert sd.best_sentence(finished, bonus=0.0) == ("b", "d", "a")


def test_bonus_trades_ending_against_length():
    # The model prefers to stop after one word (end costs nothing there, 3 later);
    # a bonus above 3 per word makes the two-word reading win.
    finished = [(("a",), -1.0), (("a", "b"), -4.0), (("a", "b", "c"), -12.0)]
    assert sd.best_sentence(finished, 0.0) == ("a",)
    assert sd.best_sentence(finished, 3.0) == ("a",)  # tie keeps the first
    assert sd.best_sentence(finished, 3.5) == ("a", "b")
    assert sd.best_sentence(finished, 20.0) == ("a", "b", "c")


def tone(seconds, freq=220.0, amp=0.5):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def quiet(seconds, amp=1e-4):
    return (amp * np.random.default_rng(0).standard_normal(int(seconds * SR))).astype(np.float32)


def test_split_three_words():
    y = np.concatenate(
        [quiet(0.3), tone(0.5), quiet(0.3), tone(0.4), quiet(0.3), tone(0.6), quiet(0.3)]
    )
    parts = sd.split_at_pauses(y)
    assert len(parts) == 3
    # each part keeps at most half the 0.3 s gap of padding on the inside
    assert len(parts[1]) <= int(0.4 * SR) + int(0.15 * SR) * 2 + 2 * sd.HOP


def test_split_merges_short_gaps_and_drops_clicks():
    y = np.concatenate(
        [quiet(0.3), tone(0.5), quiet(0.08), tone(0.5), quiet(0.3), tone(0.05), quiet(0.3)]
    )
    parts = sd.split_at_pauses(y)
    assert len(parts) == 1


def test_split_silence_is_empty():
    assert sd.split_at_pauses(np.zeros(SR, dtype=np.float32)) == []
    assert sd.split_at_pauses(np.zeros(0, dtype=np.float32)) == []
