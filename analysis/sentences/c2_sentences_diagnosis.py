"""Phase 16b, Contribution 2 on sentences: why the aligner failed its check (descriptive, added after the run).

The aligner did not pass the rule fixed in the plan (d0b4aee), so the F1 results inside sentences are not read. This
script only describes how the placed intervals differ from the true ones on the 200 joined development sequences. It
changes no result and no rule, and it is listed in the plan's deviation log.

Input: reports/sentences/c2_sentences_alignment.jsonl. Output: reports/sentences/c2_sentences_diagnosis.json.

Usage: .venv/Scripts/python.exe analysis/sentences/c2_sentences_diagnosis.py
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports" / "sentences"


def main() -> None:
    rows = [json.loads(line) for line in (REPORTS / "c2_sentences_alignment.jsonl").read_text(encoding="utf-8").splitlines()]
    true_d = np.array([r["true"][1] - r["true"][0] for r in rows])
    al_d = np.array([r["aligned"][1] - r["aligned"][0] for r in rows])
    inter = np.array([max(0.0, min(r["true"][1], r["aligned"][1]) - max(r["true"][0], r["aligned"][0])) for r in rows])
    seqs = defaultdict(list)
    for r in rows:
        seqs[r["id"]].append(r)
    by_pos = defaultdict(list)
    for rs in seqs.values():
        for i, r in enumerate(rs):
            by_pos["first" if i == 0 else "last" if i == len(rs) - 1 else "middle"].append(r["iou"])
    out = {
        "words": len(rows),
        "median_true_duration_s": round(float(np.median(true_d)), 3),
        "median_aligned_duration_s": round(float(np.median(al_d)), 3),
        "median_share_of_aligned_inside_true": round(float(np.median(inter / al_d)), 3),
        "median_share_of_true_covered": round(float(np.median(inter / true_d)), 3),
        "median_signed_start_error_s": round(float(np.median([r["aligned"][0] - r["true"][0] for r in rows])), 3),
        "median_signed_end_error_s": round(float(np.median([r["aligned"][1] - r["true"][1] for r in rows])), 3),
        "share_with_no_overlap": round(float((inter == 0).mean()), 4),
        "by_position": {p: {"words": len(v), "median_iou": round(float(np.median(v)), 3),
                            "share_iou_at_least_0.5": round(float((np.array(v) >= 0.5).mean()), 3)}
                        for p, v in by_pos.items()},
    }
    (REPORTS / "c2_sentences_diagnosis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
