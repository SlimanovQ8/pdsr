"""OOV extension tests (reports/oov_extension_plan.md section 4).

Every test here guards against a silently-wrong output, not just a crash:
the distance regression pins the frozen c590dfb-lineage values, the index
test asserts exact equality with brute force, and the admissibility test
checks the lower bound never exceeds the true distance.
"""

import json
import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "followup"))
sys.path.insert(0, str(ROOT / "analysis" / "oov"))

import lexicon as lx
import phoneme_distance as pd
import pipeline as pl
import reranker as rr
import validator as vd
from open_vocab import OpenVocab

LORA_DEV_BEAMS = ROOT / "runs" / "whisper_medium_lora_1337" / "beams_dev.jsonl"


@pytest.fixture(scope="module")
def lex() -> dict:
    return lx.load()


@pytest.fixture(scope="module")
def sub_ov(lex) -> OpenVocab:
    """OpenVocab over a reproducible sub-lexicon: brute force stays fast."""
    rng = random.Random(1337)
    sample = rng.sample(sorted(lex), 3000)
    keep = set(sample) | set(rr.VOCAB) | {"water", "watch", "knight", "night"}
    return OpenVocab(lex={w: lex[w] for w in keep if w in lex})


def beams_of(*texts: str) -> list[dict]:
    return [{"text": t, "score": -0.1 * (i + 1)} for i, t in enumerate(texts)]


# 1. Lexicon parsing


def test_lexicon_known_entry_stress_stripped(lex):
    assert lex["water"][0] == ["W", "AO", "T", "ER"]
    assert not any(re.search(r"\d", p) for pron in lex["water"] for p in pron)


def test_lexicon_multi_pronunciation_preserved(lex):
    assert ["R", "EH", "D"] in lex["read"] and ["R", "IY", "D"] in lex["read"]


def test_lexicon_excludes_non_word_keys(lex):
    import cmudict

    junk = [k for k in cmudict.dict() if not lx.WORD_RE.match(k)]
    assert junk, "cmudict should contain non-word keys for this test to bite"
    assert not any(k in lex for k in junk)
    assert all(lx.WORD_RE.match(k) for k in lex)


def test_lexicon_cache_round_trip(tmp_path, lex):
    cache = tmp_path / "lexicon.json"
    first = lx.load(cache_path=cache)
    assert cache.exists()
    second = lx.load(cache_path=cache)  # served from cache
    assert first == second == lex


def test_lexicon_cache_version_mismatch_rebuilds(tmp_path, lex):
    cache = tmp_path / "lexicon.json"
    cache.write_text(
        json.dumps(
            {"cmudict_version": "0.0.0-stale", "lexicon": {"flurgleblatt": [["B"]]}}
        ),
        encoding="utf-8",
    )
    rebuilt = lx.load(cache_path=cache)
    assert "flurgleblatt" not in rebuilt and rebuilt == lex
    assert json.loads(cache.read_text(encoding="utf-8"))["cmudict_version"] != "0.0.0-stale"


# 2. ARPAbet mapping round-trip against Contribution 1


def test_vocab_round_trip_all_185_words(lex):
    assert len(rr.VOCAB) == 185
    for w in rr.VOCAB:
        assert lex[w][0] == rr.VOCAB_PH[w], f"representation drift for {w!r}"


# 3. Validator


def test_validator_real_words_pass(lex):
    assert vd.is_valid("water", lex)
    assert vd.is_valid("About.", lex)  # case and punctuation normalized
    assert vd.is_valid("i wish", lex)  # every token checked


def test_validator_flags_non_words(lex):
    out = vd.validate("flurgle", lex)
    assert not out["valid"] and out["invalid_tokens"] == ["flurgle"]
    mixed = vd.validate("the flurgle", lex)
    assert not mixed["valid"] and mixed["invalid_tokens"] == ["flurgle"]


def test_validator_empty_output_invalid(lex):
    assert not vd.is_valid("", lex)
    assert not vd.is_valid("...", lex)


# 4. Distance regression (frozen c590dfb-lineage values)


def test_distance_regression_frozen_pairs():
    def d(a: str, b: str) -> float:
        return pd.phoneme_distance(list(rr.text_phonemes(a)), list(rr.text_phonemes(b)))

    assert d("now", "no") == 0.25
    assert d("high", "how") == 0.25
    assert d("one", "when") == pytest.approx(1 / 6)
    assert d("charge", "tired") == 0.875


# 5. Index correctness: exact equality with brute force


def test_lower_bound_is_admissible(sub_ov):
    rng = random.Random(2024)
    queries = ["now", "flurgle", "i wish", "bathroom", "crony"]
    words = rng.sample(sub_ov.words, 40)
    for q in queries:
        qph = rr.text_phonemes(q)
        lbs = sub_ov.lower_bounds(qph)
        for w in words:
            idx = sub_ov.words.index(w)
            exact = pd.phoneme_distance(list(qph), sub_ov.prons[idx])
            assert lbs[idx] <= exact + 1e-9, f"LB above exact for {q!r} vs {w!r}"


def test_index_equals_brute_force_synthetic(sub_ov):
    cases = [
        beams_of("water"),
        beams_of("flurgle"),
        beams_of("crony", "corner", "crony", "crony", "corner"),
        beams_of("i wish", "which"),
        beams_of("bye for now"),
    ]
    for beams in cases:
        fast = sub_ov.project(beams)
        slow = sub_ov.project_brute_force(beams)
        assert (fast["word"], fast["score"]) == (slow["word"], slow["score"])


def test_index_equals_brute_force_with_exclusion(sub_ov):
    for beams, exclude in [
        (beams_of("water"), "water"),
        (beams_of("now"), "now"),
        (beams_of("high", "how"), "high"),
    ]:
        fast = sub_ov.project(beams, exclude=exclude)
        slow = sub_ov.project_brute_force(beams, exclude=exclude)
        assert (fast["word"], fast["score"]) == (slow["word"], slow["score"])


@pytest.mark.skipif(not LORA_DEV_BEAMS.exists(), reason="dev beams not on this machine")
def test_index_equals_brute_force_real_dev_beams(sub_ov):
    rows = [json.loads(line) for line in LORA_DEV_BEAMS.open(encoding="utf-8")]
    for r in rows[:12]:
        fast = sub_ov.project(r["beams"])
        slow = sub_ov.project_brute_force(r["beams"])
        assert (fast["word"], fast["score"]) == (slow["word"], slow["score"])
        fast_x = sub_ov.project(r["beams"], exclude=r["ref"])
        slow_x = sub_ov.project_brute_force(r["beams"], exclude=r["ref"])
        assert (fast_x["word"], fast_x["score"]) == (slow_x["word"], slow_x["score"])


@pytest.fixture(scope="module")
def full_ov(lex) -> OpenVocab:
    return OpenVocab(lex=lex)


def test_index_equals_brute_force_full_lexicon(full_ov):
    beams = beams_of("about", "bout")
    fast = full_ov.project(beams)
    slow = full_ov.project_brute_force(beams)
    assert (fast["word"], fast["score"]) == (slow["word"], slow["score"])


# 6. End-to-end fixtures through validator + extended projection


def test_e2e_valid_vocab_word_kept_by_both_policies(full_ov):
    beams = beams_of("water")
    for policy in pl.POLICIES:
        out = pl.extended_free(beams, full_ov, policy=policy)
        assert out["word"] == "water"
        assert out["flagged"] is False


def test_e2e_non_word_is_flagged_and_projected_to_a_real_word(full_ov):
    beams = beams_of("flurgle")
    for policy in pl.POLICIES:
        out = pl.extended_free(beams, full_ov, policy=policy)
        assert out["flagged"] is True
        assert out["projected"] is True
        assert out["word"] in full_ov.lex  # fallback = best real-word neighbour


def test_e2e_flag_only_keeps_valid_raw_under_exclusion(full_ov):
    out = pl.extended_free(beams_of("water"), full_ov, policy="flag-only", exclude="water")
    assert out["word"] == "water" and out["projected"] is False


def test_e2e_projection_identity_on_vocab_words(full_ov):
    for w in ("water", "now", "high"):
        assert full_ov.project(beams_of(w))["word"] == w


def test_e2e_empty_beams_fall_back_to_raw(full_ov):
    out = pl.extended_free(beams_of("...", "..."), full_ov, policy="project-all")
    assert out["word"] == "" and out["flagged"] is True


# 7. Determinism


def test_projection_deterministic_across_instances(lex):
    rng = random.Random(7)
    keep = set(rng.sample(sorted(lex), 2000)) | set(rr.VOCAB)
    sub = {w: lex[w] for w in keep if w in lex}
    a, b = OpenVocab(lex=sub), OpenVocab(lex=sub)
    for beams in [beams_of("water"), beams_of("crony", "corner"), beams_of("flurgle")]:
        ra, rb = a.project(beams), b.project(beams)
        assert (ra["word"], ra["score"]) == (rb["word"], rb["score"])
        xa = a.project(beams, exclude="water")
        xb = b.project(beams, exclude="water")
        assert (xa["word"], xa["score"]) == (xb["word"], xb["score"])


def test_homophone_ties_break_alphabetically(lex):
    """A genuine bare-node tie, constructed so stage 2 must resolve it.

    The instance's lexicon contains no 185-vocabulary word, so stage 1 is
    empty, both homophones (identical variant-0 pronunciations, neither in
    the vocabulary) score identically in stage 2, and the alphabetical rule
    is the only thing separating them.
    """
    assert lex["knight"][0] == lex["nite"][0], "fixture needs true homophones"
    assert "knight" not in rr.VOCAB and "nite" not in rr.VOCAB
    tiny = OpenVocab(lex={w: lex[w] for w in ("knight", "nite", "dog", "cat")})
    out = tiny.project(beams_of("night"))
    assert out["verified"] > 0
    assert out["word"] == "knight"  # alphabetical winner of the exact tie
    slow = tiny.project_brute_force(beams_of("night"))
    assert (out["word"], out["score"]) == (slow["word"], slow["score"])


# 8. Stage-2 coverage: fixtures that provably enter the verify loop
# (added after an adversarial review showed every earlier fixture broke out
# of stage 2 before verifying a single lexicon candidate)


ZEROSHOT_DEV_BEAMS = ROOT / "runs" / "whisper_medium_zeroshot_1337" / "beams_dev.jsonl"


def test_stage2_reached_and_equals_brute_force_synthetic(full_ov):
    """A long non-vocabulary word keeps every boosted vocabulary score below
    1 - LB of its own lexicon entry, so stage 2 must run and identity must
    win. An inadmissible lower bound or broken stop rule fails here."""
    out = full_ov.project(beams_of("refrigerator"))
    assert out["verified"] > 0, "fixture no longer enters the stage-2 verify loop"
    assert out["word"] == "refrigerator"
    slow = full_ov.project_brute_force(beams_of("refrigerator"))
    assert (out["word"], out["score"]) == (slow["word"], slow["score"])


def test_stage2_excluded_word_can_win(full_ov):
    """The exclude-skip clause is what lets a leave-word-out truth win as a
    bare lexicon node; deleting `w != exclude` in stage 2 must fail this test.

    Lonely words (nearest vocabulary neighbour beyond distance 0.5) are found
    from the committed C1 distance matrix, so no remaining boosted score can
    reach the excluded word's bare 1.0.
    """
    matrix = json.loads(
        (ROOT / "analysis" / "contribution1" / "phoneme_distance_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    lonely = [w for w in rr.VOCAB if not matrix.get(w) or min(matrix[w].values()) > 0.5]
    assert lonely, "no lonely vocabulary word exists; fixture premise broken"
    w = lonely[0]
    out = full_ov.project(beams_of(w), exclude=w)
    assert out["verified"] > 0
    assert out["word"] == w, "excluded truth failed to win as a bare lexicon node"
    slow = full_ov.project_brute_force(beams_of(w), exclude=w)
    assert (out["word"], out["score"]) == (slow["word"], slow["score"])


@pytest.mark.skipif(
    not ZEROSHOT_DEV_BEAMS.exists(), reason="zero-shot dev beams not on this machine"
)
def test_stage2_equals_brute_force_real_zeroshot_beams(sub_ov):
    """Real zero-shot rows are the ones that stress the index in production."""
    rows = [json.loads(line) for line in ZEROSHOT_DEV_BEAMS.open(encoding="utf-8")]
    checked = 0
    for r in rows:
        total_ph = sum(len(rr.text_phonemes(rr.norm(b["text"]))) for b in r["beams"])
        if total_ph > 60:
            continue  # keep brute force tractable; length is not what stage 2 tests
        fast = sub_ov.project(r["beams"], exclude=r["ref"])
        if fast["verified"] == 0:
            continue
        slow = sub_ov.project_brute_force(r["beams"], exclude=r["ref"])
        assert (fast["word"], fast["score"]) == (slow["word"], slow["score"])
        checked += 1
        if checked == 3:
            break
    assert checked > 0, "no real zero-shot row entered the stage-2 verify loop"


def test_lower_bound_admissible_on_pathological_long_hyp(sub_ov):
    """Repetition-loop hallucinations produce very long phoneme strings; the
    LB must stay below the exact distance there too."""
    hyp = "a" * 300  # G2P: 300 repeated vowels
    qph = rr.text_phonemes(hyp)
    assert len(qph) >= 250
    lbs = sub_ov.lower_bounds(qph)
    rng = random.Random(42)
    for w in rng.sample(sub_ov.words, 25):
        idx = sub_ov.words.index(w)
        exact = pd.phoneme_distance(list(qph), sub_ov.prons[idx])
        assert lbs[idx] <= exact + 1e-9
