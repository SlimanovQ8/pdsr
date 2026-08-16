"""OOV extension: THE single frozen-test evaluation.

Run once, after the configuration freeze entry in
reports/oov_extension_plan.md (policy flag-only, gate 0.18, gamma 1.0),
authorized by Sulaiman. The measurement code is eval_dev.evaluate, unchanged;
only the input differs (runs/whisper_medium_lora_1337/beams_test.jsonl,
n=68). The headline system is the frozen configuration (auto_ext_flag-only);
every other column is a by-construction reference, reported the same way the
follow-up's gate artifact reported its references, never used for selection.

Sanity anchors: free_raw in-vocab and vocab in-vocab must reproduce the
frozen Stage 1 verification (55/68 each); vocab under leave-word-out must be
0/68 by construction. The script refuses to overwrite an existing result
file: one pass means one pass.

Usage: python eval_test.py
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "followup"))
sys.path.insert(0, str(Path(__file__).parent))

from eval_dev import evaluate
from open_vocab import OpenVocab

BEAMS = ROOT / "runs" / "whisper_medium_lora_1337" / "beams_test.jsonl"
OUT = ROOT / "reports" / "oov" / "oov_test_results.json"
FROZEN_POLICY = "flag-only"
EXPECTED_FREE_INVOCAB = 55  # frozen Stage 1 verification value
EXPECTED_VOCAB_INVOCAB = 55


def main() -> None:
    if OUT.exists():
        raise SystemExit(
            f"{OUT} already exists: the frozen test set is evaluated once. "
            "Delete the artifact deliberately if a re-run was truly authorized."
        )
    ov = OpenVocab()
    t0 = time.perf_counter()
    res = evaluate(BEAMS, ov)
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    res["frozen_policy"] = FROZEN_POLICY

    ex, n = res["exact"], res["n"]
    anchors = {
        "free_raw_invocab": (ex["invocab"]["free_raw"], EXPECTED_FREE_INVOCAB),
        "vocab_invocab": (ex["invocab"]["vocab"], EXPECTED_VOCAB_INVOCAB),
        "vocab_oov_by_construction": (ex["oov"]["vocab"], 0),
    }
    res["anchors_ok"] = all(got == want for got, want in anchors.values())
    for name, (got, want) in anchors.items():
        status = "OK" if got == want else "MISMATCH"
        print(f"anchor {name}: {got}/{n} (expected {want}) {status}")
    if not res["anchors_ok"]:
        print("WARNING: an anchor failed; numbers below are suspect, investigate first")

    print(f"\n=== frozen test pass (n={n}, wall {res['wall_s']}s) ===")
    for cond in ("invocab", "oov"):
        parts = ", ".join(f"{s} {v}/{n}" for s, v in ex[cond].items())
        print(f"  {cond:8}: {parts}")
    p1 = res["path1"]
    print(
        f"  path1   : flagged {p1['n_flagged']}/{n} "
        f"(raw wrong {p1['flagged_raw_wrong']}, raw correct {p1['flagged_raw_correct']})"
    )
    head_in = ex["invocab"][f"auto_ext_{FROZEN_POLICY}"]
    head_oov = ex["oov"][f"auto_ext_{FROZEN_POLICY}"]
    print(f"\nHEADLINE (frozen config, auto_ext_{FROZEN_POLICY}): "
          f"in-vocab {head_in}/{n}, simulated OOV {head_oov}/{n}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
