"""Contribution 2, Phase D: the per-word acoustic degradation score.

Per the plan (section 5), fixed before this script ran:

    degradation(w) = 0.5 * shared_error_rate(w) + 0.5 * acoustic_deviation(w)

  shared_error_rate(w): fraction of the word's 4 clips classified WW-same in
      the extended taxonomy (both probe systems produced the identical wrong
      output).
  acoustic_deviation(w): |z| of the word's mean F1 against the CC-word
      centroid, F1 being the only feature that survived Phase B's Holm
      screening; scaled to [0, 1] by the maximum |z| across the vocabulary
      (choice recorded in the plan status log).

Output: reports/contribution2/degradation_scores.json with the full ranked
185-word list plus component values.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
C2 = ROOT / "reports" / "contribution2"

clips = [json.loads(l) for l in (C2 / "taxonomy_extended.jsonl").open(encoding="utf-8")]
feats = [json.loads(l) for l in (C2 / "acoustic_features.jsonl").open(encoding="utf-8")]

per_word_cat = defaultdict(Counter)
for c in clips:
    per_word_cat[c["ref"]][c["category"]] += 1

per_word_f1 = defaultdict(list)
for f in feats:
    if f.get("f1_mean") is not None:
        per_word_f1[f["ref"]].append(f["f1_mean"])

words = sorted(per_word_cat)
assert len(words) == 185

# CC-word centroid: words with at least one CC clip and no WW-same clip
cc_words = [
    w for w in words
    if per_word_cat[w].get("CC", 0) > 0 and per_word_cat[w].get("WW-same", 0) == 0
]
cc_f1 = [float(np.mean(per_word_f1[w])) for w in cc_words if per_word_f1[w]]
centroid_mean, centroid_std = float(np.mean(cc_f1)), float(np.std(cc_f1, ddof=1))
print(f"CC-word centroid: n={len(cc_f1)} words, F1 mean {centroid_mean:.1f} Hz, sd {centroid_std:.1f}")

rows = []
for w in words:
    n_clips = sum(per_word_cat[w].values())
    ser = per_word_cat[w].get("WW-same", 0) / n_clips
    if per_word_f1[w]:
        word_f1 = float(np.mean(per_word_f1[w]))
        z = abs(word_f1 - centroid_mean) / centroid_std
    else:
        word_f1, z = None, 0.0
    rows.append(
        {
            "word": w,
            "n_clips": n_clips,
            "shared_error_rate": round(ser, 3),
            "mean_f1_hz": round(word_f1, 1) if word_f1 else None,
            "f1_abs_z": round(z, 3),
        }
    )

zmax = max(r["f1_abs_z"] for r in rows)
low_side = 0
for r in rows:
    r["acoustic_deviation"] = round(r["f1_abs_z"] / zmax, 3)
    r["degradation"] = round(0.5 * r["shared_error_rate"] + 0.5 * r["acoustic_deviation"], 3)
    if r["mean_f1_hz"] is not None and r["mean_f1_hz"] < centroid_mean and r["f1_abs_z"] > 1:
        low_side += 1

rows.sort(key=lambda r: -r["degradation"])
for rank, r in enumerate(rows, 1):
    r["rank"] = rank

n_high_z = sum(1 for r in rows if r["f1_abs_z"] > 1)
out = {
    "alpha": 0.5,
    "cc_centroid": {"n_words": len(cc_f1), "f1_mean": round(centroid_mean, 1), "f1_sd": round(centroid_std, 1)},
    "z_scale_max": round(zmax, 3),
    "n_words_abs_z_gt_1": n_high_z,
    "n_of_those_on_low_side": low_side,
    "ranking": rows,
}
(C2 / "degradation_scores.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
)

print(f"words with |z| > 1: {n_high_z}, of which on the low-F1 side: {low_side}")
print("\nmost degraded (top 15):")
for r in rows[:15]:
    print(
        f"  {r['rank']:3d}. {r['word']:14s} degradation {r['degradation']:.3f}  "
        f"(shared-error rate {r['shared_error_rate']:.2f}, F1 {r['mean_f1_hz']} Hz, |z| {r['f1_abs_z']:.2f})"
    )
print("\nbest preserved (bottom 15):")
for r in rows[-15:]:
    print(
        f"  {r['rank']:3d}. {r['word']:14s} degradation {r['degradation']:.3f}  "
        f"(shared-error rate {r['shared_error_rate']:.2f}, F1 {r['mean_f1_hz']} Hz, |z| {r['f1_abs_z']:.2f})"
    )
