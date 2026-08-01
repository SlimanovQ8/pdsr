"""Follow-up Stage 3: the automatic OOV gate.

Signal: best probability-weighted phonetic similarity of the beam list to any
vocabulary word (computed WITHOUT the clip's true word in the OOV condition,
as a real deployment would). Decision: signal >= threshold routes to
Vocabulary Mode, else Free Mode.

Commands:
  tune <beams_dev.jsonl>            grid-search the threshold on dev only
  test <beams_test.jsonl> <out.json> single frozen-test evaluation at the
                                     pre-registered threshold
"""

import json
import sys
from pathlib import Path

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "followup"))
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))

import two_mode as tm

PREREGISTERED_THRESHOLD = 0.18  # recorded in followup_two_mode_plan.md after dev tuning


def signals(beams_path: Path) -> list[dict]:
    rows = [json.loads(l) for l in beams_path.open(encoding="utf-8")]
    out = []
    for r in rows:
        out.append(
            {
                "ref": r["ref"],
                "beams": r["beams"],
                "sig_invocab": tm.best_vocab_similarity(r["beams"]),
                "sig_oov": tm.best_vocab_similarity(r["beams"], exclude=r["ref"]),
            }
        )
    return out


def cmd_tune(beams_path: Path) -> None:
    data = signals(beams_path)
    print(f"dev clips: {len(data)} (each contributes one in-vocab and one simulated-OOV case)")
    print(f"{'threshold':>10} {'route in-vocab to VOCAB':>24} {'route OOV to FREE':>18} {'balanced acc':>13}")
    best = None
    for t in [round(0.10 + 0.01 * i, 2) for i in range(15)]:
        tp = sum(1 for d in data if d["sig_invocab"] >= t) / len(data)
        tn = sum(1 for d in data if d["sig_oov"] < t) / len(data)
        bal = (tp + tn) / 2
        marker = ""
        if best is None or bal > best[1]:
            best = (t, bal)
            marker = "  <- best so far"
        print(f"{t:>10} {tp:>24.3f} {tn:>18.3f} {bal:>13.3f}{marker}")
    print(f"\nbest threshold on dev: {best[0]} (balanced accuracy {best[1]:.3f})")
    print("record this value as PREREGISTERED_THRESHOLD and in the plan before the test run")


def cmd_test(beams_path: Path, out_path: Path) -> None:
    t = PREREGISTERED_THRESHOLD
    data = signals(beams_path)
    n = len(data)

    invocab_routed_vocab = sum(1 for d in data if d["sig_invocab"] >= t)
    oov_routed_free = sum(1 for d in data if d["sig_oov"] < t)

    # end-to-end AUTO mode accuracy
    auto_invocab_ok = 0
    for d in data:
        if d["sig_invocab"] >= t:
            pick = tm.vocab_mode(d["beams"])["word"]
        else:
            pick = tm.free_mode(d["beams"])
        auto_invocab_ok += pick == d["ref"]

    auto_oov_ok = 0
    for d in data:
        if d["sig_oov"] >= t:
            pick = tm.rerank_excluding(d["beams"], exclude=d["ref"])["word"]
        else:
            pick = tm.free_mode(d["beams"])
        auto_oov_ok += pick == d["ref"]

    free_ok = sum(1 for d in data if tm.free_mode(d["beams"]) == d["ref"])

    result = {
        "threshold": t,
        "n_clips": n,
        "routing": {
            "invocab_to_vocab": invocab_routed_vocab,
            "invocab_to_free": n - invocab_routed_vocab,
            "oov_to_free": oov_routed_free,
            "oov_to_vocab": n - oov_routed_free,
            "balanced_accuracy": round((invocab_routed_vocab / n + oov_routed_free / n) / 2, 3),
        },
        "end_to_end_exact": {
            "auto_on_invocab": auto_invocab_ok,
            "auto_on_simulated_oov": auto_oov_ok,
            "free_reference_both_cases": free_ok,
            "vocab_reference_invocab": 55,
            "vocab_reference_oov": 0,
        },
    }
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        cmd_tune(Path(sys.argv[2]))
    else:
        cmd_test(Path(sys.argv[2]), Path(sys.argv[3]))
