"""Phase 12a of EXTENSION_PLAN.md: the frozen analyses of Chapters 5, 7 and 8 for LoRA seeds 2024 and 42.

Nothing is tuned. Every setting is the one already frozen for seed 1337: the re-ranker at gamma 1.0 (P12) and with
the graph switched off (gamma 0, L10); the routing gate at 0.18 (P13); the dictionary extension at its frozen
configuration, flag-only (P14, db58db2); the acoustic features already extracted (L2); and the procedures of
stage4_deployment.py (taxonomy and contrast, L6) and robustness_checks.py part 3 (F1 intervals of the adapted
contrast, L8). The analysis code is imported from those scripts or copied line for line; only the run is a parameter.

Commands (from the repo root):
  anchor   run every analysis on seed 1337's saved candidate lists and stop unless it reproduces the reported
           numbers (phaseD_lora_test.json, followup_oov_simulation.json, followup_gate_results.json,
           oov_test_results.json, followup_stage4.json). Reads only results that already exist.
  dev      the development check for seeds 2024 and 42 (80 development lists each, exported on 19 October with
           export_beams.py for the P15 development step): Chapters 5 and 8 on development, and Chapter 7's taxonomy
           and contrast on the development part only. Writes reports/followup/seed_gap_dev.json.
  test     the single test pass (P16). Needs runs/whisper_medium_lora_{2024,42}/beams_test.jsonl, exported with
           analysis/contribution1/export_beams.py after this script is committed. Writes
           reports/followup/seed_gap_test.json with all three seeds and refuses to overwrite it.
"""

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
for sub in ("contribution1", "followup", "oov", "contribution2"):
    sys.path.insert(0, str(ROOT / "analysis" / sub))
sys.path.insert(0, str(ROOT))

import phoneme_distance as pd
import reranker as rr
import robustness_checks as rc
import stage3_gate as sg
import two_mode as tm
from eval_dev import evaluate as extension_evaluate
from open_vocab import OpenVocab

from pdsr.metrics.wer_cer import wer

RUNS = ROOT / "runs"
C2 = ROOT / "reports" / "contribution2"
OUT_DIR = ROOT / "reports" / "followup"
SEEDS = (2024, 42)
GAMMA = 1.0
POLICY = "flag-only"
FEATURES = [
    "duration_s", "voiced_fraction", "f0_median", "f0_cv",
    "f1_mean", "f2_mean", "f1_range", "f2_range",
    "rms_cv", "interior_dip_ratio",
]


def run_name(seed: int) -> str:
    return f"whisper_medium_lora_{seed}"


def beams_path(seed: int, split: str) -> Path:
    return RUNS / run_name(seed) / f"beams_{split}.jsonl"


def load(seed: int, split: str) -> list[dict]:
    return [json.loads(line) for line in beams_path(seed, split).open(encoding="utf-8")]


# ---------------------------------------------------------------- Chapter 5


def chapter5(rows: list[dict]) -> dict:
    """Re-ranker on the adapted model (P12) and with the graph switched off (L10)."""
    refs = [r["ref"] for r in rows]
    free = [rr.norm(r["beams"][0]["text"]) for r in rows]
    picks = [rr.rerank(r["beams"], GAMMA)["word"] for r in rows]
    picks0 = [rr.rerank(r["beams"], 0.0)["word"] for r in rows]
    ok_f = [f == ref for f, ref in zip(free, refs)]
    ok_r = [p == ref for p, ref in zip(picks, refs)]
    return {
        "n": len(rows),
        "free_exact": sum(ok_f),
        "reranked_exact": sum(ok_r),
        "wer_free": round(wer(refs, [r["beams"][0]["text"] for r in rows]), 1),
        "wer_reranked": round(wer(refs, picks), 1),
        "fixed": sum(1 for a, b in zip(ok_f, ok_r) if b and not a),
        "broken": sum(1 for a, b in zip(ok_f, ok_r) if a and not b),
        "graph_off_exact": sum(p == ref for p, ref in zip(picks0, refs)),
        "graph_off_changed_decisions": sum(a != b for a, b in zip(picks, picks0)),
    }


# ---------------------------------------------------------------- Chapter 8


def chapter8(seed: int, split: str, ov: OpenVocab) -> dict:
    """Two modes and leave-word-out (L5), the gate at 0.18 (P13), the dictionary extension (P14)."""
    rows = load(seed, split)
    n = len(rows)
    free_ok = sum(tm.free_mode(r["beams"]) == r["ref"] for r in rows)
    vocab_ok = sum(tm.vocab_mode(r["beams"])["word"] == r["ref"] for r in rows)
    dists = []
    for r in rows:
        forced = tm.rerank_excluding(r["beams"], exclude=r["ref"])
        dists.append(pd.phoneme_distance(list(rr.text_phonemes(r["ref"])), list(rr.text_phonemes(forced["word"]))))

    t = sg.PREREGISTERED_THRESHOLD
    data = sg.signals(beams_path(seed, split))
    inv_vocab = sum(1 for d in data if d["sig_invocab"] >= t)
    oov_free = sum(1 for d in data if d["sig_oov"] < t)
    auto_in = sum(
        (tm.vocab_mode(d["beams"])["word"] if d["sig_invocab"] >= t else tm.free_mode(d["beams"])) == d["ref"]
        for d in data
    )
    auto_oov = sum(
        (tm.rerank_excluding(d["beams"], exclude=d["ref"])["word"] if d["sig_oov"] >= t
         else tm.free_mode(d["beams"])) == d["ref"]
        for d in data
    )

    ext = extension_evaluate(beams_path(seed, split), ov)
    return {
        "n": n,
        "modes": {"free_exact": free_ok, "vocab_exact": vocab_ok},
        "leave_word_out": {
            "free_exact": free_ok,
            "vocab_exact_by_construction": 0,
            "mean_distance_truth_to_forced_pick": round(sum(dists) / n, 3),
        },
        "gate": {
            "threshold": t,
            "invocab_to_vocab": inv_vocab,
            "oov_to_free": oov_free,
            "balanced_accuracy": round((inv_vocab / n + oov_free / n) / 2, 3),
            "auto_on_invocab": auto_in,
            "auto_on_simulated_oov": auto_oov,
        },
        "extension": {
            "policy": POLICY,
            "invocab": ext["exact"]["invocab"][f"auto_ext_{POLICY}"],
            "oov": ext["exact"]["oov"][f"auto_ext_{POLICY}"],
            "exact": ext["exact"],
            "path1": ext["path1"],
        },
    }


# ---------------------------------------------------------------- Chapter 7


def taxonomy(seed: int, splits: tuple[str, ...]) -> list[dict]:
    """stage4_deployment.py, Part 1, for one run."""
    clips = []
    for split in splits:
        for r in load(seed, split):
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
            clips.append({"file": file_key, "split": split, "ref": r["ref"], "free": free, "vocab": vocab,
                          "category": cat})
    return clips


def stage4_contrast(clips: list[dict], feats_by_file: dict) -> dict:
    """stage4_deployment.py, Part 2: errors (anything but MM-correct) against correct, Holm as written there."""
    err = [feats_by_file[c["file"]] for c in clips if c["category"] != "MM-correct"]
    ok = [feats_by_file[c["file"]] for c in clips if c["category"] == "MM-correct"]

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
        results.append({
            "feature": feat, "n_err": len(a), "n_ok": len(b),
            "err_median": round(float(np.median(a)), 3),
            "ok_median": round(float(np.median(b)), 3),
            "p_raw": float(p),
            "cliffs_delta": round(cliffs_delta(a, b), 3),
        })
    tested = [r for r in results if not r.get("skipped")]
    tested.sort(key=lambda r: r["p_raw"])
    m = len(tested)
    for i, r in enumerate(tested):
        r["p_holm"] = round(min(1.0, r["p_raw"] * (m - i)), 4)
        r["p_raw"] = round(r["p_raw"], 4)
        r["significant_at_0.05"] = r["p_holm"] < 0.05
    return {"n_err": len(err), "n_ok": len(ok), "features": results}


def f1_intervals(clips: list[dict], feats: list[dict]) -> dict:
    """robustness_checks.py part 3 for the adapted contrast, with the same random-number sequence (the unadapted
    intervals are drawn first, as in that script, so seed 1337 reproduces its printed values)."""
    rng = np.random.default_rng(rc.SEED)
    ww = [f for f in feats if f["category"] == "WW-same"]
    cc = [f for f in feats if f["category"] == "CC"]
    a = [f["f1_mean"] for f in ww if f["f1_mean"] is not None]
    b = [f["f1_mean"] for f in cc if f["f1_mean"] is not None]
    rc.boot_records(a, b, rng)
    rc.boot_words(rc.grouped(ww, "f1_mean"), rc.grouped(cc, "f1_mean"), rng)

    by_file = {f["file"]: f for f in feats}
    err = [dict(by_file[c["file"]], ref=c["ref"]) for c in clips if c["category"] in ("MM-wrong-agree", "MM-wrong-differ")]
    ok = [dict(by_file[c["file"]], ref=c["ref"]) for c in clips if c["category"] == "MM-correct"]
    a = [f["f1_mean"] for f in err if f["f1_mean"] is not None]
    b = [f["f1_mean"] for f in ok if f["f1_mean"] is not None]
    rec = rc.boot_records(a, b, rng)
    words = rc.boot_words(rc.grouped(err, "f1_mean"), rc.grouped(ok, "f1_mean"), rng)
    return {
        "n_err": len(a), "n_ok": len(b),
        "delta": round(rc.cliff(a, b), 3),
        "ci_records": [round(float(x), 2) for x in rec],
        "ci_words": [round(float(x), 2) for x in words],
    }


def chapter7(seed: int, splits: tuple[str, ...]) -> dict:
    feats = [json.loads(line) for line in (C2 / "acoustic_features.jsonl").open(encoding="utf-8")]
    feats_by_file = {f["file"]: f for f in feats}
    clips = taxonomy(seed, splits)
    return {
        "splits": list(splits),
        "n_clips": len(clips),
        "taxonomy": dict(Counter(c["category"] for c in clips)),
        "contrast": stage4_contrast(clips, feats_by_file),
        "f1_adapted": f1_intervals(clips, feats),
        "clips": clips,
    }


# ---------------------------------------------------------------- commands


def all_chapters(seed: int, ov: OpenVocab, test: bool) -> dict:
    split = "test" if test else "dev"
    return {
        "run": run_name(seed),
        "chapter5": chapter5(load(seed, split)),
        "chapter7": chapter7(seed, ("dev", "test") if test else ("dev",)),
        "chapter8": chapter8(seed, split, ov),
    }


def check(name: str, got, want) -> bool:
    ok = got == want
    print(f"  {'OK ' if ok else 'MISMATCH'} {name}: {got} (reported {want})")
    return ok


def cmd_anchor(ov: OpenVocab) -> dict:
    res = all_chapters(1337, ov, test=True)
    phd = json.loads((ROOT / "reports/contribution1/phaseD_lora_test.json").read_text(encoding="utf-8"))
    sim = json.loads((C2 / "followup_oov_simulation.json").read_text(encoding="utf-8"))
    gate = json.loads((C2 / "followup_gate_results.json").read_text(encoding="utf-8"))
    oov = json.loads((ROOT / "reports/oov/oov_test_results.json").read_text(encoding="utf-8"))
    s4 = json.loads((C2 / "followup_stage4.json").read_text(encoding="utf-8"))
    c5, c7, c8 = res["chapter5"], res["chapter7"], res["chapter8"]
    print("anchor: seed 1337 against the reported results")
    oks = [
        check("Ch5 free exact", c5["free_exact"], phd["baseline_exact"]),
        check("Ch5 re-ranked exact", c5["reranked_exact"], phd["reranked_exact"]),
        check("Ch5 WER free / re-ranked (P15 table)", (c5["wer_free"], c5["wer_reranked"]), (19.1, 19.1)),
        check("Ch5 graph off changes no decision (L10)", c5["graph_off_changed_decisions"], 0),
        check("Ch8 leave-word-out mean distance", c8["leave_word_out"]["mean_distance_truth_to_forced_pick"],
              sim["mean_distance_truth_to_forced_pick"]),
        check("Ch8 gate routing", (c8["gate"]["invocab_to_vocab"], c8["gate"]["oov_to_free"],
                                   c8["gate"]["balanced_accuracy"]),
              (gate["routing"]["invocab_to_vocab"], gate["routing"]["oov_to_free"],
               gate["routing"]["balanced_accuracy"])),
        check("Ch8 auto in-vocab / simulated OOV", (c8["gate"]["auto_on_invocab"], c8["gate"]["auto_on_simulated_oov"]),
              (gate["end_to_end_exact"]["auto_on_invocab"], gate["end_to_end_exact"]["auto_on_simulated_oov"])),
        check("Ch8 extension exact (all systems)", c8["extension"]["exact"], oov["exact"]),
        check("Ch7 taxonomy", c7["taxonomy"], s4["taxonomy"]),
        check("Ch7 contrast", c7["contrast"], s4["acoustic_contrast"]),
        check("Ch7 clips", c7["clips"], s4["clips"]),
    ]
    print(f"  F1, adapted contrast (compare with robustness_checks.py part 3): {c7['f1_adapted']}")
    if not all(oks):
        raise SystemExit("anchor failed: the code does not reproduce seed 1337; stop and investigate")
    print("anchor passed: every reported seed-1337 number is reproduced")
    return res


def cmd_dev(ov: OpenVocab) -> None:
    out = {"split": "dev", "made_at": datetime.now().isoformat(timespec="seconds"), "runs": {}}
    for seed in (1337, *SEEDS):
        res = all_chapters(seed, ov, test=False)
        out["runs"][seed] = res
        summary(seed, res)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "seed_gap_dev.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")


def cmd_test(ov: OpenVocab) -> None:
    path = OUT_DIR / "seed_gap_test.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the test pass is run once")
    for seed in SEEDS:
        if not beams_path(seed, "test").exists():
            raise SystemExit(f"missing {beams_path(seed, 'test')}: export it with export_beams.py first")
    out = {"split": "test", "made_at": datetime.now().isoformat(timespec="seconds"), "runs": {}}
    out["runs"][1337] = cmd_anchor(ov)
    for seed in SEEDS:
        out["runs"][seed] = all_chapters(seed, ov, test=True)
    for seed, res in out["runs"].items():
        summary(seed, res)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")


def summary(seed: int, res: dict) -> None:
    c5, c7, c8 = res["chapter5"], res["chapter7"], res["chapter8"]
    f1 = next(f for f in c7["contrast"]["features"] if f["feature"] == "f1_mean")
    print(f"\nseed {seed}")
    print(f"  Ch5: free {c5['free_exact']}/{c5['n']} -> re-ranked {c5['reranked_exact']}/{c5['n']} "
          f"(fixed {c5['fixed']}, broken {c5['broken']}; WER {c5['wer_free']} -> {c5['wer_reranked']}); "
          f"graph off {c5['graph_off_exact']}, changed {c5['graph_off_changed_decisions']}")
    print(f"  Ch7 ({'+'.join(c7['splits'])}, {c7['n_clips']} clips): {c7['taxonomy']}; F1 delta (stage 4) "
          f"{f1.get('cliffs_delta')} p_holm {f1.get('p_holm')}; adapted F1 {c7['f1_adapted']}")
    g, e = c8["gate"], c8["extension"]
    print(f"  Ch8: free {c8['modes']['free_exact']}, vocab {c8['modes']['vocab_exact']}; gate bal. acc. "
          f"{g['balanced_accuracy']}, auto {g['auto_on_invocab']} in-vocab / {g['auto_on_simulated_oov']} OOV; "
          f"extension {e['invocab']} / {e['oov']} (flagged {e['path1']['n_flagged']})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    ov = OpenVocab()
    {"anchor": cmd_anchor, "dev": cmd_dev, "test": cmd_test}[cmd](ov)
