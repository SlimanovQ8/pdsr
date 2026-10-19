"""Seed variation and paired comparisons for the adaptation study, added during thesis revision.

All descriptive (nothing is tuned): reads the saved test predictions of the five
configurations (P1 to P11 in the test-set log) and reports

1. word error counts (hits, substitutions, deletions, insertions) per run, under
   the same normalisation as the reported WER;
2. agreement across the three seeds of each adapted configuration: how many test
   recordings are recognised exactly by all three runs, by some, and by none;
3. the errors of each adapted configuration, with how many seeds make them;
4. paired differences in exact-word accuracy (each recording scored as the
   fraction of the three seeds that recognise it exactly), with 95% percentile
   bootstrap intervals that resample words, keeping all test recordings of a
   word together.

Inputs: runs/<run>/predictions.jsonl. Prints results only.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pdsr.metrics.wer_cer import normalize_text

RUNS = ROOT / "runs"
SEEDS = (1337, 2024, 42)
ADAPTED = {"LoRA": "whisper_medium_lora", "AdaLoRA": "whisper_medium_adalora",
           "wav2vec2 top-4": "wav2vec2_large_top4ft"}
ZERO = {"Whisper zero-shot": "whisper_medium_zeroshot_1337", "wav2vec2 zero-shot": "wav2vec2_large_zeroshot_1337"}
SEED = 20261014
N_BOOT = 10000


def load(run):
    rows = [json.loads(l) for l in (RUNS / run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l]
    return {Path(r["audio"]).name: (normalize_text(r["ref"]), normalize_text(r["hyp"])) for r in rows}


def counts(pred):
    keys = sorted(pred)
    o = jiwer.process_words([pred[k][0] for k in keys], [pred[k][1] for k in keys])
    return dict(hits=o.hits, sub=o.substitutions, dele=o.deletions, ins=o.insertions,
                hyp_words=o.hits + o.substitutions + o.insertions, wer=round(100 * o.wer, 1))


def main():
    rng = np.random.default_rng(SEED)
    print("1. Word error counts (normalised as for the reported WER)")
    for name, run in ZERO.items():
        print(f"  {name:22s} {counts(load(run))}")
    per_rec = {}
    for name, base in ADAPTED.items():
        preds = [load(f"{base}_{s}") for s in SEEDS]
        for s, p in zip(SEEDS, preds):
            print(f"  {name:15s} seed {s:4d} {counts(p)}")
        keys = sorted(preds[0])
        correct = np.array([[p[k][0] == p[k][1] for k in keys] for p in preds])  # seeds x recordings
        per_rec[name] = dict(zip(keys, correct.mean(0)))
        n_ok = correct.sum(0)
        print(f"\n2. {name}: recordings exact in all 3 seeds {int((n_ok == 3).sum())}, in 1 or 2 "
              f"{int(((n_ok > 0) & (n_ok < 3)).sum())}, in none {int((n_ok == 0).sum())} (of {len(keys)})")
        errs = Counter()
        for p in preds:
            for k in keys:
                if p[k][0] != p[k][1]:
                    errs[(p[k][0], p[k][1])] += 1
        print(f"3. {name}: errors (reference -> output: seeds)")
        print("   " + ", ".join(f"{r}->{h}:{c}" for (r, h), c in sorted(errs.items(), key=lambda x: (-x[1], x[0]))))
        print()

    keys = sorted(per_rec["LoRA"])
    word_of = {k: k.rsplit("_s", 1)[0] for k in keys}
    words = sorted(set(word_of.values()))
    by_word = defaultdict(list)
    for k in keys:
        by_word[word_of[k]].append(k)
    print(f"4. Paired differences in exact-word accuracy, percentage points; {len(keys)} recordings, {len(words)} words")
    for a, b in (("LoRA", "AdaLoRA"), ("LoRA", "wav2vec2 top-4"), ("AdaLoRA", "wav2vec2 top-4")):
        d = {k: per_rec[a][k] - per_rec[b][k] for k in keys}
        point = 100 * np.mean(list(d.values()))
        boots = []
        for _ in range(N_BOOT):
            pick = rng.choice(len(words), len(words), replace=True)
            vals = [d[k] for i in pick for k in by_word[words[i]]]
            boots.append(100 * np.mean(vals))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"   {a} minus {b}: {point:+.1f} [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
