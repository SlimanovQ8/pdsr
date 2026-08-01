"""Contribution 2, Phase C: articulatory clustering of shared errors.

Word level analysis over all 185 vocabulary words (4 clips each in the
extended taxonomy). A word is a "shared-error word" if at least one of its
clips is WW-same (both systems produced the identical wrong output).

Tests, Holm-corrected together:
  binary word features (Fisher exact, odds ratio): initial manner classes
  (one vs rest, classes with >= 9 words), initial place classes (same rule),
  contains fricative, contains consonant cluster
  continuous word features (Mann-Whitney + Cliff's delta): vowel ratio,
  word length in phonemes

Output: reports/contribution2/phaseC_stats.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))

C2 = ROOT / "reports" / "contribution2"
vocab = json.loads(
    (ROOT / "analysis" / "contribution1" / "vocab_phonemes.json").read_text(encoding="utf-8")
)
clips = [json.loads(l) for l in (C2 / "taxonomy_extended.jsonl").open(encoding="utf-8")]

per_word = defaultdict(Counter)
for c in clips:
    per_word[c["ref"]][c["category"]] += 1

words = sorted(vocab)
shared = {w for w in words if per_word[w].get("WW-same", 0) > 0}
print(f"words: {len(words)}, shared-error words (>=1 WW-same clip): {len(shared)}")


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return float((gt - lt) / (len(a) * len(b)))


results = []

# binary features: one-vs-rest classes plus global flags
manner_counts = Counter(vocab[w]["initial_manner"] for w in words)
place_counts = Counter(vocab[w]["initial_place"] for w in words)
binary_tests = []
for manner, n_class in manner_counts.items():
    if n_class >= 9:
        binary_tests.append((f"initial manner: {manner}", lambda w, m=manner: vocab[w]["initial_manner"] == m))
for place, n_class in place_counts.items():
    if n_class >= 9:
        binary_tests.append((f"initial place: {place}", lambda w, p=place: vocab[w]["initial_place"] == p))
binary_tests.append(("contains fricative", lambda w: vocab[w]["has_fricative"]))
binary_tests.append(("contains consonant cluster", lambda w: vocab[w]["has_cluster"]))

for name, pred in binary_tests:
    a = sum(1 for w in words if w in shared and pred(w))
    b = sum(1 for w in words if w in shared and not pred(w))
    c_ = sum(1 for w in words if w not in shared and pred(w))
    d = sum(1 for w in words if w not in shared and not pred(w))
    odds, p = fisher_exact([[a, b], [c_, d]])
    results.append(
        {
            "feature": name, "type": "binary",
            "shared_with": a, "shared_without": b,
            "other_with": c_, "other_without": d,
            "odds_ratio": round(float(odds), 3) if np.isfinite(odds) else None,
            "p_raw": float(p),
        }
    )

for name, key in (("vowel ratio", "vowel_ratio"), ("word length (phonemes)", "n_phonemes")):
    a = [vocab[w][key] for w in words if w in shared]
    b = [vocab[w][key] for w in words if w not in shared]
    _stat, p = mannwhitneyu(a, b, alternative="two-sided")
    results.append(
        {
            "feature": name, "type": "continuous",
            "shared_median": round(float(np.median(a)), 3),
            "other_median": round(float(np.median(b)), 3),
            "cliffs_delta": round(cliffs_delta(a, b), 3),
            "p_raw": float(p),
        }
    )

results.sort(key=lambda r: r["p_raw"])
m = len(results)
for i, r in enumerate(results):
    r["p_holm"] = round(min(1.0, r["p_raw"] * (m - i)), 4)
    r["p_raw"] = round(r["p_raw"], 4)
    r["significant_at_0.05"] = r["p_holm"] < 0.05

out = {
    "n_words": len(words),
    "n_shared_error_words": len(shared),
    "shared_error_words": sorted(shared),
    "tests": results,
}
(C2 / "phaseC_stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

for r in results:
    sig = " *" if r["significant_at_0.05"] else ""
    if r["type"] == "binary":
        print(
            f"  {r['feature']:32s} OR {str(r['odds_ratio']):>7}  "
            f"shared {r['shared_with']}/{r['shared_with'] + r['shared_without']}  "
            f"other {r['other_with']}/{r['other_with'] + r['other_without']}  "
            f"p_holm {r['p_holm']}{sig}"
        )
    else:
        print(
            f"  {r['feature']:32s} shared {r['shared_median']} vs other {r['other_median']}  "
            f"delta {r['cliffs_delta']:+.3f}  p_holm {r['p_holm']}{sig}"
        )
