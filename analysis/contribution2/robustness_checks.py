"""Robustness checks on the Contribution 2 F1 contrast, added during thesis revision.

Three checks, all descriptive (nothing is tuned):

1. Vowel identity: is the lower F1 in shared-error recordings explained by the
   vowels the words contain? Expected F1 per word = mean of published adult
   reference F1 values (Hillenbrand et al., 1995, men) for the vowels in its
   CMUdict pronunciation; residual = observed F1 minus a straight-line fit of
   observed on expected F1 over all 740 recordings.
2. Unit of analysis: every feature compared again with one value per word
   (mean of that word's recordings), Holm-corrected across features.
3. Uncertainty: 95% percentile bootstrap intervals for Cliff's delta, resampling
   recordings and, separately, resampling words (keeping all their recordings),
   for the unadapted contrast (Phase B) and the adapted contrast (Stage 4).

Inputs: reports/contribution2/acoustic_features.jsonl, followup_stage4.json,
analysis/contribution1/vocab_phonemes.json. Prints results only.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
C2 = ROOT / "reports" / "contribution2"
SEED = 20261013
N_BOOT = 10000
FEATURES = ["duration_s", "voiced_fraction", "f0_median", "f0_cv", "f1_mean",
            "f2_mean", "f1_range", "f2_range", "rms_cv", "interior_dip_ratio"]
F1_REF = {"IY": 342, "IH": 427, "EY": 476, "EH": 580, "AE": 588, "AA": 768, "AO": 652,
          "OW": 497, "UH": 469, "UW": 378, "AH": 560, "ER": 474,
          "AY": (768 + 427) / 2, "AW": (768 + 469) / 2, "OY": (652 + 427) / 2}


def cliff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))


def holm(pvals):
    order = np.argsort(pvals)
    out, prev, m = [0.0] * len(pvals), 0.0, len(pvals)
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (m - rank) * pvals[i]))
        out[i] = prev
    return out


def boot_records(a, b, rng):
    a, b = np.asarray(a), np.asarray(b)
    d = [cliff(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(N_BOOT)]
    return np.percentile(d, [2.5, 97.5])


def boot_words(ga, gb, rng):
    ka, kb = list(ga), list(gb)
    d = []
    for _ in range(N_BOOT):
        a = np.concatenate([ga[k] for k in rng.choice(ka, len(ka))])
        b = np.concatenate([gb[k] for k in rng.choice(kb, len(kb))])
        d.append(cliff(a, b))
    return np.percentile(d, [2.5, 97.5])


def grouped(rows, feature):
    g = defaultdict(list)
    for r in rows:
        if r.get(feature) is not None:
            g[r["ref"]].append(r[feature])
    return {k: np.array(v) for k, v in g.items()}


def main():
    rng = np.random.default_rng(SEED)
    feats = [json.loads(line) for line in (C2 / "acoustic_features.jsonl").open(encoding="utf-8")]
    vocab = json.loads((ROOT / "analysis" / "contribution1" / "vocab_phonemes.json").read_text(encoding="utf-8"))
    ww = [f for f in feats if f["category"] == "WW-same"]
    cc = [f for f in feats if f["category"] == "CC"]

    print("1. Vowel identity (F1)")
    rows = [f for f in feats if f["f1_mean"] is not None]
    for f in rows:
        f["exp_f1"] = float(np.mean([F1_REF[p] for p in vocab[f["ref"]]["phonemes"] if p in F1_REF]))
    x = np.array([f["exp_f1"] for f in rows])
    y = np.array([f["f1_mean"] for f in rows])
    slope, icpt = np.polyfit(x, y, 1)
    for f in rows:
        f["resid"] = f["f1_mean"] - (slope * f["exp_f1"] + icpt)
    for key in ("f1_mean", "exp_f1", "resid"):
        a = [f[key] for f in rows if f["category"] == "WW-same"]
        b = [f[key] for f in rows if f["category"] == "CC"]
        print(f"   {key:8s} WW {np.median(a):7.1f}  CC {np.median(b):7.1f}  delta {cliff(a, b):+.3f}  p {mannwhitneyu(a, b).pvalue:.4f}")

    print("2. Word level (one mean per word), Holm across features")
    res = []
    for feat in FEATURES:
        a = [v.mean() for v in grouped(ww, feat).values()]
        b = [v.mean() for v in grouped(cc, feat).values()]
        if np.ptp(a + b) == 0:
            print(f"   {feat:18s} constant, not tested")
            continue
        res.append((feat, cliff(a, b), mannwhitneyu(a, b).pvalue, len(a), len(b)))
    for (feat, d, p, na, nb), ph in zip(res, holm([r[2] for r in res])):
        print(f"   {feat:18s} words {na} vs {nb}  delta {d:+.3f}  p {p:.4f}  p_holm {ph:.3f}")

    print("3. Bootstrap 95% intervals for Cliff's delta (F1)")
    a = [f["f1_mean"] for f in ww if f["f1_mean"] is not None]
    b = [f["f1_mean"] for f in cc if f["f1_mean"] is not None]
    print(f"   unadapted: delta {cliff(a, b):+.3f}  records {boot_records(a, b, rng).round(2)}  "
          f"words {boot_words(grouped(ww, 'f1_mean'), grouped(cc, 'f1_mean'), rng).round(2)}")
    by_file = {f["file"]: f for f in feats}
    s4 = json.loads((C2 / "followup_stage4.json").read_text(encoding="utf-8"))["clips"]
    err = [dict(by_file[c["file"]], ref=c["ref"]) for c in s4 if c["category"] in ("MM-wrong-agree", "MM-wrong-differ")]
    ok = [dict(by_file[c["file"]], ref=c["ref"]) for c in s4 if c["category"] == "MM-correct"]
    a = [f["f1_mean"] for f in err if f["f1_mean"] is not None]
    b = [f["f1_mean"] for f in ok if f["f1_mean"] is not None]
    print(f"   adapted:   delta {cliff(a, b):+.3f}  records {boot_records(a, b, rng).round(2)}  "
          f"words {boot_words(grouped(err, 'f1_mean'), grouped(ok, 'f1_mean'), rng).round(2)}")


if __name__ == "__main__":
    main()
