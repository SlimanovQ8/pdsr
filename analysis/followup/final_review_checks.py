"""Checks asked for in the supervisor's final review of the report (comments of 1 December 2026).

All descriptive: nothing is tuned and no model is run. They read results that already exist (the acoustic
features of L2 and L6, the saved outputs of P16 to P23) and, for check A2 only, the 73 processed recordings of
the two groups of Chapter 6, to measure F1 once more with the median over frames. Test-set log row L11.

A. Chapter 6 (acoustic contrast of the unadapted recognisers, shared errors against both correct)
   A1. Words with one vowel only: is the F1 contrast still there when no averaging over vowels is needed?
   A2. Outliers: F1 of each recording as the median over its voiced frames, in place of the mean.
B. Chapter 7 (the contrast on the adapted system)
   B1. The contrast on the 68 test recordings alone, and on the 80 development recordings alone, for each seed.
   B2. A direct test of the difference between the adapted delta (148 recordings) and the unadapted delta
       (740 recordings): 95% bootstrap interval of the difference, resampling the 185 words jointly.
C. Chapter 9 (single words after sentence training)
   C1. Sentence run against the augmented word run of the same seed on the 68 test words: difference in
       exact-word accuracy with a 95% bootstrap interval that resamples words, beside the exact McNemar test.

Output: reports/followup/final_review_checks.json, and the same numbers printed.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis" / "contribution2"))

import robustness_checks as rc  # noqa: E402

from pdsr.metrics.wer_cer import normalize_text  # noqa: E402

C2 = ROOT / "reports" / "contribution2"
OUT = ROOT / "reports" / "followup" / "final_review_checks.json"
SEED = 20261204
N_BOOT = 10000
SEEDS = (1337, 2024, 42)


def r2(x):
    return round(float(x), 2)


def contrast(err, ok, rng, key="f1_mean"):
    """Cliff's delta of `key`, first group against second, with the two bootstrap intervals of Chapter 6."""
    a = [f[key] for f in err if f.get(key) is not None]
    b = [f[key] for f in ok if f.get(key) is not None]
    rec = rc.boot_records(a, b, rng)
    words = rc.boot_words(rc.grouped(err, key), rc.grouped(ok, key), rng)
    return {"n_first": len(a), "n_second": len(b), "words_first": len(rc.grouped(err, key)),
            "words_second": len(rc.grouped(ok, key)), "median_first": round(float(np.median(a)), 1),
            "median_second": round(float(np.median(b)), 1), "delta": r2(rc.cliff(a, b)),
            "ci_records": [r2(x) for x in rec], "ci_words": [r2(x) for x in words]}


def frame_median_f1(path: Path) -> float | None:
    """F1 of one recording as in phase_b_acoustics.py (Burg, 10 ms step, 5,000 Hz, voiced frames), but the median."""
    import parselmouth

    snd = parselmouth.Sound(str(path))
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=400.0)
    voiced = pitch.selected_array["frequency"] > 0
    if not voiced.any():
        return None
    formants = snd.to_formant_burg(time_step=0.01, maximum_formant=5000.0)
    vals = [formants.get_value_at_time(1, t) for t in pitch.xs()[voiced]]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.median(vals)) if vals else None


def joint_difference(feats_all, clips, rng):
    """Adapted delta minus unadapted delta, resampling the vocabulary words jointly (all recordings of a word)."""
    by_file = {f["file"]: f for f in feats_all}
    groups = {"ww": defaultdict(list), "cc": defaultdict(list), "err": defaultdict(list), "ok": defaultdict(list)}
    for f in feats_all:
        if f["f1_mean"] is None:
            continue
        if f["category"] == "WW-same":
            groups["ww"][f["ref"]].append(f["f1_mean"])
        elif f["category"] == "CC":
            groups["cc"][f["ref"]].append(f["f1_mean"])
    for c in clips:
        v = by_file[c["file"]]["f1_mean"]
        if v is None:
            continue
        groups["ok" if c["category"] == "MM-correct" else "err"][c["ref"]].append(v)
    words = sorted({f["ref"] for f in feats_all})

    def deltas(pick):
        vals = {g: [x for w in pick for x in groups[g].get(w, [])] for g in groups}
        if min(len(v) for v in vals.values()) == 0:
            return None
        return rc.cliff(vals["ww"], vals["cc"]), rc.cliff(vals["err"], vals["ok"])

    d_un, d_ad = deltas(words)
    diffs, skipped = [], 0
    for _ in range(N_BOOT):
        got = deltas(list(rng.choice(words, len(words))))
        if got is None:
            skipped += 1
            continue
        diffs.append(got[1] - got[0])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    share_positive = float(np.mean(np.array(diffs) > 0))
    return {"delta_unadapted": r2(d_un), "delta_adapted": r2(d_ad), "difference": r2(d_ad - d_un),
            "ci_words_joint": [round(float(lo), 3), round(float(hi), 3)],
            "share_of_resamples_above_zero": round(share_positive, 3),
            "resamples_skipped": skipped}


def load_words(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {Path(r["audio"]).stem: normalize_text(r["ref"]) == normalize_text(r["hyp"]) for r in rows}


def paired_words(a: dict, b: dict, rng):
    """Difference in exact-word accuracy, a minus b, in percentage points, with a word-resampled bootstrap."""
    keys = sorted(a)
    assert keys == sorted(b)
    d = {k: float(a[k]) - float(b[k]) for k in keys}
    by_word = defaultdict(list)
    for k in keys:
        by_word[k.rsplit("_s", 1)[0]].append(k)
    words = sorted(by_word)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(len(words), len(words), replace=True)
        boots.append(100 * np.mean([d[k] for i in pick for k in by_word[words[i]]]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"recordings": len(keys), "words": len(words), "difference_pp": round(100 * float(np.mean(list(d.values()))), 1),
            "ci_words_pp": [round(float(lo), 1), round(float(hi), 1)]}


def main():
    rng = np.random.default_rng(SEED)
    feats = [json.loads(line) for line in (C2 / "acoustic_features.jsonl").open(encoding="utf-8")]
    vocab = json.loads((ROOT / "analysis" / "contribution1" / "vocab_phonemes.json").read_text(encoding="utf-8"))
    n_vowels = {w: sum(p in rc.F1_REF for p in v["phonemes"]) for w, v in vocab.items()}
    ww = [f for f in feats if f["category"] == "WW-same"]
    cc = [f for f in feats if f["category"] == "CC"]
    out = {"seed": SEED, "resamples": N_BOOT}

    # A1
    out["A1_vowels_per_word"] = {str(k): sum(v == k for v in n_vowels.values()) for k in sorted(set(n_vowels.values()))}
    out["A1_recordings_with_more_than_one_vowel"] = {
        "shared_error": sum(n_vowels[f["ref"]] > 1 for f in ww), "both_correct": sum(n_vowels[f["ref"]] > 1 for f in cc)}
    out["A1_one_vowel_words_only"] = contrast([f for f in ww if n_vowels[f["ref"]] == 1],
                                               [f for f in cc if n_vowels[f["ref"]] == 1], rng)

    # A2
    for f in ww + cc:
        f["f1_frame_median"] = frame_median_f1(ROOT / "data" / "processed" / f["split"] / "audio" / f["file"])
    out["A2_frame_mean"] = contrast(ww, cc, rng, "f1_mean")
    out["A2_frame_median"] = contrast(ww, cc, rng, "f1_frame_median")
    gap = [abs(f["f1_frame_median"] - f["f1_mean"]) for f in ww + cc if f["f1_frame_median"] is not None]
    out["A2_mean_minus_median_abs_hz"] = {"median": round(float(np.median(gap)), 1), "max": round(float(np.max(gap)), 1)}
    out["A2_partitions_read"] = {s: sum(f["split"] == s for f in ww + cc) for s in ("train", "dev", "test")}

    # B
    gap_runs = json.loads((ROOT / "reports" / "followup" / "seed_gap_test.json").read_text(encoding="utf-8"))["runs"]
    by_file = {f["file"]: f for f in feats}
    out["B1_by_partition"], out["B2_difference"] = {}, {}
    for seed in SEEDS:
        clips = gap_runs[str(seed)]["chapter7"]["clips"]
        per = {}
        for split in ("test", "dev"):
            err = [dict(by_file[c["file"]], ref=c["ref"]) for c in clips if c["split"] == split and c["category"] != "MM-correct"]
            ok = [dict(by_file[c["file"]], ref=c["ref"]) for c in clips if c["split"] == split and c["category"] == "MM-correct"]
            per[split] = contrast(err, ok, rng)
        out["B1_by_partition"][str(seed)] = per
        out["B2_difference"][str(seed)] = joint_difference(feats, clips, rng)

    # C1
    runs = ROOT / "runs"
    out["C1_single_words"] = {}
    pairs = [("plain", 1337, "whisper_medium_lora_sentences_1337")] + [
        ("random", s, f"whisper_medium_lora_sentences_random_{s}") for s in SEEDS]
    per_seed = {}
    for data, seed, run in pairs:
        sent = load_words(runs / run / "predictions_test_words.jsonl")
        word = load_words(runs / f"whisper_medium_lora_aug_{seed}" / "predictions.jsonl")
        out["C1_single_words"][f"{data}_{seed}"] = paired_words(sent, word, rng)
        if data == "random":
            per_seed[seed] = (sent, word)
    keys = sorted(per_seed[1337][0])
    mean_sent = {k: np.mean([per_seed[s][0][k] for s in SEEDS]) for k in keys}
    mean_word = {k: np.mean([per_seed[s][1][k] for s in SEEDS]) for k in keys}
    out["C1_single_words"]["random_mean_of_three_seeds"] = paired_words(mean_sent, mean_word, rng)

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
