"""Contribution 2, Phase B: acoustic signatures of shared-error words.

Step 1: extend the Phase A taxonomy over train+dev+test (740 clips, both
        models) as pre-authorized in the plan for statistical power.
Step 2: extract acoustic features per clip from the processed 16 kHz audio:
        duration, voiced fraction, F0 median and variability, F1/F2 means and
        ranges, RMS energy statistics, interior energy dips.
Step 3: contrast WW-same clips against CC clips with Mann-Whitney U and
        Cliff's delta, Holm-corrected across features.

Outputs (reports/contribution2/):
    taxonomy_extended.jsonl, acoustic_features.jsonl, phaseB_stats.json
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import parselmouth
from scipy.stats import mannwhitneyu

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))

OUTDIR = ROOT / "reports" / "contribution2"
RUNS = {
    "whisper": ROOT / "runs" / "whisper_medium_zeroshot_1337",
    "wav2vec2": ROOT / "runs" / "wav2vec2_large_zeroshot_1337",
}
SPLIT_FILES = {"train": "predictions_train.jsonl", "dev": "predictions_dev.jsonl", "test": "predictions.jsonl"}

FEATURES = [
    "duration_s", "voiced_fraction", "f0_median", "f0_cv",
    "f1_mean", "f2_mean", "f1_range", "f2_range",
    "rms_cv", "interior_dip_ratio",
]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower())).strip()


# ---------------------------------------------------------------- step 1: taxonomy
def build_extended_taxonomy() -> list[dict]:
    out_path = OUTDIR / "taxonomy_extended.jsonl"
    clips = []
    for split in ("train", "dev", "test"):
        per_model = {}
        for model, run in RUNS.items():
            rows = {}
            for line in (run / SPLIT_FILES[split]).open(encoding="utf-8"):
                r = json.loads(line)
                fname = r["audio"].replace("\\", "/").split("/")[-1]
                rows[fname] = r
            per_model[model] = rows
        assert set(per_model["whisper"]) == set(per_model["wav2vec2"])
        for fname in sorted(per_model["whisper"]):
            ref = per_model["whisper"][fname]["ref"]
            h_w = norm(per_model["whisper"][fname]["hyp"])
            h_v = norm(per_model["wav2vec2"][fname]["hyp"])
            ok_w, ok_v = h_w == ref, h_v == ref
            if ok_w and ok_v:
                cat = "CC"
            elif ok_w:
                cat = "RW-whisper"
            elif ok_v:
                cat = "RW-wav2vec2"
            elif h_w == h_v:
                cat = "WW-same"
            else:
                cat = "WW-diff"
            clips.append(
                {"file": fname, "split": split, "ref": ref, "whisper": h_w,
                 "wav2vec2": h_v, "category": cat}
            )
    with out_path.open("w", encoding="utf-8") as f:
        for c in clips:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return clips


# ---------------------------------------------------------------- step 2: features
def extract_features(clips: list[dict]) -> list[dict]:
    out_path = OUTDIR / "acoustic_features.jsonl"
    if out_path.exists():
        cached = [json.loads(l) for l in out_path.open(encoding="utf-8")]
        if len(cached) == len(clips):
            print("feature cache hit, skipping extraction")
            return cached

    feats = []
    for i, c in enumerate(clips):
        wav = ROOT / "data" / "processed" / c["split"] / "audio" / c["file"]
        snd = parselmouth.Sound(str(wav))
        y, _sr = librosa.load(str(wav), sr=16000)

        pitch = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=400.0)
        f0_all = pitch.selected_array["frequency"]
        voiced_mask = f0_all > 0
        f0 = f0_all[voiced_mask]
        voiced_fraction = float(voiced_mask.mean()) if len(f0_all) else 0.0

        f1_vals, f2_vals = [], []
        if voiced_mask.any():
            formants = snd.to_formant_burg(time_step=0.01, maximum_formant=5000.0)
            times = pitch.xs()[voiced_mask]
            for t in times:
                f1 = formants.get_value_at_time(1, t)
                f2 = formants.get_value_at_time(2, t)
                if not np.isnan(f1):
                    f1_vals.append(f1)
                if not np.isnan(f2):
                    f2_vals.append(f2)

        rms = librosa.feature.rms(y=y, frame_length=512, hop_length=128)[0]
        rms_med = float(np.median(rms)) if len(rms) else 0.0
        active = rms > 0.2 * (rms.max() if len(rms) else 1)
        if active.any():
            first, last = np.argmax(active), len(active) - np.argmax(active[::-1]) - 1
            interior = rms[first : last + 1]
            interior_dip_ratio = float((interior < 0.3 * rms_med).mean()) if len(interior) else 0.0
        else:
            interior_dip_ratio = 0.0

        feats.append(
            {
                "file": c["file"], "split": c["split"], "ref": c["ref"],
                "category": c["category"],
                "duration_s": round(len(y) / 16000, 3),
                "voiced_fraction": round(voiced_fraction, 3),
                "f0_median": round(float(np.median(f0)), 1) if len(f0) else None,
                "f0_cv": round(float(np.std(f0) / np.mean(f0)), 3) if len(f0) > 1 else None,
                "f1_mean": round(float(np.mean(f1_vals)), 1) if f1_vals else None,
                "f2_mean": round(float(np.mean(f2_vals)), 1) if f2_vals else None,
                "f1_range": round(float(np.ptp(f1_vals)), 1) if len(f1_vals) > 1 else None,
                "f2_range": round(float(np.ptp(f2_vals)), 1) if len(f2_vals) > 1 else None,
                "rms_cv": round(float(np.std(rms) / np.mean(rms)), 3) if len(rms) else None,
                "interior_dip_ratio": round(interior_dip_ratio, 3),
            }
        )
        if (i + 1) % 100 == 0:
            print(f"  features {i + 1}/{len(clips)}", flush=True)

    with out_path.open("w", encoding="utf-8") as f:
        for row in feats:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return feats


# ---------------------------------------------------------------- step 3: contrast
def cliffs_delta(a: list[float], b: list[float]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return float((gt - lt) / (len(a) * len(b)))


def contrast(feats: list[dict]) -> dict:
    ww = [f for f in feats if f["category"] == "WW-same"]
    cc = [f for f in feats if f["category"] == "CC"]
    results = []
    for feat in FEATURES:
        a = [f[feat] for f in ww if f.get(feat) is not None]
        b = [f[feat] for f in cc if f.get(feat) is not None]
        if len(a) < 5 or len(b) < 5:
            results.append({"feature": feat, "n_ww": len(a), "n_cc": len(b), "skipped": True})
            continue
        _stat, p = mannwhitneyu(a, b, alternative="two-sided")
        results.append(
            {
                "feature": feat, "n_ww": len(a), "n_cc": len(b),
                "ww_median": round(float(np.median(a)), 3),
                "cc_median": round(float(np.median(b)), 3),
                "p_raw": float(p),
                "cliffs_delta": round(cliffs_delta(a, b), 3),
            }
        )
    tested = [r for r in results if not r.get("skipped")]
    tested.sort(key=lambda r: r["p_raw"])
    m = len(tested)
    for i, r in enumerate(tested):
        r["p_holm"] = round(min(1.0, r["p_raw"] * (m - i)), 4)
        r["p_raw"] = round(r["p_raw"], 4)
        r["significant_at_0.05"] = r["p_holm"] < 0.05
    return {"n_ww_clips": len(ww), "n_cc_clips": len(cc), "features": results}


def main() -> None:
    clips = build_extended_taxonomy()
    counts = Counter(c["category"] for c in clips)
    print(f"extended taxonomy: {len(clips)} clips")
    for cat in ("CC", "WW-same", "WW-diff", "RW-whisper", "RW-wav2vec2"):
        print(f"  {cat:12s} {counts.get(cat, 0):4d} ({100 * counts.get(cat, 0) / len(clips):.1f}%)")

    feats = extract_features(clips)
    stats = contrast(feats)
    (OUTDIR / "phaseB_stats.json").write_text(
        json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\ncontrast: WW-same n={stats['n_ww_clips']} vs CC n={stats['n_cc_clips']}")
    for r in stats["features"]:
        if r.get("skipped"):
            print(f"  {r['feature']:20s} skipped (too few samples)")
            continue
        sig = " *" if r.get("significant_at_0.05") else ""
        print(
            f"  {r['feature']:20s} WW {r['ww_median']:>8} vs CC {r['cc_median']:>8}  "
            f"delta {r['cliffs_delta']:+.3f}  p_holm {r['p_holm']}{sig}"
        )


if __name__ == "__main__":
    main()
