"""Follow-up Stage 4: Contribution 2 Phases A and B re-run on the deployed
configuration.

The probes are now the deployment's two modes over the fine-tuned model's
beams (dev+test, 148 clips): Free Mode (raw best beam) and Vocabulary Mode
(frozen re-ranker). Part 1 is the mode-agreement taxonomy; Part 2 contrasts
the acoustic features of the deployed system's residual-error clips against
its correct clips, asking whether the Phase B signature (lowered F1) survives
personalization.

Outputs: reports/contribution2/followup_stage4.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "followup"))
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))

import two_mode as tm

C2 = ROOT / "reports" / "contribution2"
FEATURES = [
    "duration_s", "voiced_fraction", "f0_median", "f0_cv",
    "f1_mean", "f2_mean", "f1_range", "f2_range",
    "rms_cv", "interior_dip_ratio",
]

feats_by_file = {
    f["file"]: f
    for f in (json.loads(l) for l in (C2 / "acoustic_features.jsonl").open(encoding="utf-8"))
}

clips = []
for split, fname in (("dev", "beams_dev.jsonl"), ("test", "beams_test.jsonl")):
    path = ROOT / "runs" / "whisper_medium_lora_1337" / fname
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        free = tm.free_mode(r["beams"])
        vocab = tm.vocab_mode(r["beams"])["word"]
        ok_f, ok_v = free == r["ref"], vocab == r["ref"]
        if ok_f and ok_v:
            cat = "MM-correct"
        elif ok_v and not ok_f:
            cat = "MM-vocab-rescue"
        elif ok_f and not ok_v:
            cat = "MM-vocab-cost"
        elif free == vocab:
            cat = "MM-wrong-agree"
        else:
            cat = "MM-wrong-differ"
        file_key = r["audio"].replace("\\", "/").split("/")[-1]
        clips.append(
            {
                "file": file_key, "split": split, "ref": r["ref"],
                "free": free, "vocab": vocab, "category": cat,
            }
        )

counts = Counter(c["category"] for c in clips)
n = len(clips)
print(f"deployment taxonomy over {n} dev+test clips:")
for cat, cnt in counts.most_common():
    print(f"  {cat:16s} {cnt:4d} ({100 * cnt / n:.1f}%)")

# Part 2: acoustic contrast, deployed errors vs deployed correct
err = [feats_by_file[c["file"]] for c in clips if c["category"] != "MM-correct"]
ok = [feats_by_file[c["file"]] for c in clips if c["category"] == "MM-correct"]
print(f"\nacoustic contrast: residual-error clips n={len(err)} vs correct clips n={len(ok)}")


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return float((gt - lt) / (len(a) * len(b)))


results = []
for feat in FEATURES:
    a = [f[feat] for f in err if f.get(feat) is not None]
    b = [f[feat] for f in ok if f.get(feat) is not None]
    if len(a) < 5 or len(b) < 5:
        results.append({"feature": feat, "skipped": True})
        continue
    _stat, p = mannwhitneyu(a, b, alternative="two-sided")
    results.append(
        {
            "feature": feat, "n_err": len(a), "n_ok": len(b),
            "err_median": round(float(np.median(a)), 3),
            "ok_median": round(float(np.median(b)), 3),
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

out = {
    "n_clips": n,
    "taxonomy": dict(counts),
    "acoustic_contrast": {"n_err": len(err), "n_ok": len(ok), "features": results},
    "clips": clips,
}
(C2 / "followup_stage4.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

for r in tested:
    sig = " *" if r["significant_at_0.05"] else ""
    print(
        f"  {r['feature']:20s} err {r['err_median']:>8} vs ok {r['ok_median']:>8}  "
        f"delta {r['cliffs_delta']:+.3f}  p_holm {r['p_holm']}{sig}"
    )
