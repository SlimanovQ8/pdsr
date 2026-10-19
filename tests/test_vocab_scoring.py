"""Full-vocabulary scoring (IMPROVEMENT_PLAN.md Phase 2): unit tests.

Model tests run openai/whisper-tiny (real weights, CPU, fp32) on the 1 s
fixture tone, so they check the mechanics (labels, padding, masking, teacher
forcing), not recognition quality. The greedy consistency check on the real
model runs in Phase 3 on development recordings.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))

import reranker as rr  # noqa: E402  (sys.path bootstrap above)
import vocab_scoring as vs  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "tiny.wav"
TRAIN_MANIFEST = ROOT / "data" / "processed" / "train" / "manifest.jsonl"
VOCAB = list(rr.VOCAB)


@pytest.fixture(scope="module")
def medium_processor():
    pytest.importorskip("transformers")
    from transformers import WhisperProcessor

    # same arguments as pdsr.models.whisper_peft.load_whisper
    return WhisperProcessor.from_pretrained(
        "openai/whisper-medium", language="en", task="transcribe"
    )


@pytest.fixture(scope="module")
def tiny():
    """(model, processor, input_features) for whisper-tiny on the fixture."""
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


def test_vocabulary_is_the_training_text():
    if not TRAIN_MANIFEST.exists():
        pytest.skip("processed data not present")
    texts = {json.loads(line)["text"] for line in TRAIN_MANIFEST.open(encoding="utf-8")}
    assert texts == set(VOCAB)
    assert len(VOCAB) == 185


def test_labels_equal_training_labels(medium_processor):
    from datasets import Dataset

    from pdsr.data.dataset import attach_whisper_transform

    rows = [{"audio_path": str(FIXTURE), "text": w} for w in VOCAB]
    train_labels = attach_whisper_transform(Dataset.from_list(rows), medium_processor)[:]["labels"]
    ours = vs.label_ids(medium_processor.tokenizer, VOCAB)
    assert ours == [list(x) for x in train_labels]

    tok = medium_processor.tokenizer
    prompt = vs.prompt_ids(tok)
    assert tok.convert_ids_to_tokens(prompt) == [
        "<|startoftranscript|>",
        "<|en|>",
        "<|transcribe|>",
        "<|notimestamps|>",
    ]
    assert all(ids[:4] == prompt and ids[-1] == tok.eos_token_id for ids in ours)
    assert {len(ids) - 4 for ids in ours} >= {2, 3}  # one- and two-token words both occur


@pytest.mark.slow
def test_token_counts_are_word_tokens_plus_endoftext(tiny):
    model, processor, feats = tiny
    _sums, counts = vs.score_vocab(model, processor, feats, VOCAB)
    expected = [len(ids) - 4 for ids in vs.label_ids(processor.tokenizer, VOCAB)]
    assert counts.tolist() == expected


@pytest.mark.slow
def test_batched_equals_one_word_at_a_time(tiny):
    model, processor, feats = tiny
    sums, counts = vs.score_vocab(model, processor, feats, VOCAB)
    enc = vs.encode(model, feats)
    labels = vs.label_ids(processor.tokenizer, VOCAB)
    for i, ids in enumerate(labels):
        s1, c1 = vs.score_sequences(model, enc, [ids], 4)
        assert c1[0] == counts[i]
        assert s1[0] == pytest.approx(sums[i], abs=1e-4), VOCAB[i]
    # and through the public entry point
    s_one, _ = vs.score_vocab(model, processor, feats, ["bathroom"])
    assert s_one[0] == pytest.approx(sums[VOCAB.index("bathroom")], abs=1e-4)


@pytest.mark.slow
def test_scores_equal_manual_teacher_forced_pass(tiny):
    import torch

    model, processor, feats = tiny
    words = ["water", "bring", "bathroom", "don't"]  # 1, 2, 3 tokens; one outside the vocabulary
    sums, _ = vs.score_vocab(model, processor, feats, words)
    for word, got in zip(words, sums, strict=True):
        ids = processor.tokenizer(word).input_ids
        with torch.no_grad():
            logits = model(input_features=feats, decoder_input_ids=torch.tensor([ids[:-1]])).logits[
                0
            ]
        manual = sum(
            float(torch.log_softmax(logits[t].float(), dim=-1)[ids[t + 1]])
            for t in range(3, len(ids) - 1)
        )
        assert got == pytest.approx(manual, abs=1e-4), word


@pytest.mark.slow
def test_same_input_twice_gives_identical_scores(tiny):
    model, processor, feats = tiny
    a = vs.score_vocab(model, processor, feats, VOCAB)
    b = vs.score_vocab(model, processor, feats, VOCAB)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


@pytest.mark.slow
def test_teacher_forcing_matches_greedy_generation(tiny):
    """The machinery behind the Phase 3 sanity check: the scorer gives the
    greedy sequence the log-probability generation computed for it."""
    model, processor, feats = tiny
    seq, greedy_lp, n = vs.greedy_logprob(model, processor, feats)
    sums, counts = vs.score_sequences(model, vs.encode(model, feats), [seq], 4)
    assert counts[0] == n
    assert sums[0] == pytest.approx(greedy_lp, abs=1e-3)


def test_variants():
    sums = np.array([-2.0, -3.0, -6.0])
    counts = np.array([2, 3, 3])
    assert vs.variant_scores(sums, counts, "V1").tolist() == [-2.0, -3.0, -6.0]
    assert vs.variant_scores(sums, counts, "V2").tolist() == [-1.0, -1.0, -2.0]
    with pytest.raises(ValueError, match="pre-declared"):
        vs.variant_scores(sums, counts, "V3")


def test_leave_word_out_helper():
    words = ["bed", "bread", "red", "head"]
    scores = [-1.5, -0.5, -0.9, -4.0]
    assert vs.predict(scores, words) == "bread"
    assert vs.predict(scores, words, exclude="bread") == "red"
    assert vs.predict(scores, words, exclude="bed") == "bread"
    assert vs.margin(scores, words) == pytest.approx(0.4)
    assert vs.margin(scores, words, exclude="bread") == pytest.approx(0.6)
    with pytest.raises(ValueError, match="not in the vocabulary"):
        vs.predict(scores, words, exclude="spaceship")


def test_ties_keep_vocabulary_order():
    assert vs.predict([-1.0, -1.0, -2.0], ["b", "a", "c"]) == "b"
