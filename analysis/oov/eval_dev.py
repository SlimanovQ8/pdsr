"""OOV extension: the dev-only evaluation (plan section 3; test set untouched).

For every dev clip, both conditions are measured:
  in-vocab      : nothing removed (the deployment's normal case)
  simulated OOV : leave-word-out, the clip's true word stripped of vocabulary
                  and graph privileges but present in the CMUdict lexicon

and these systems are derived from one projection per (clip, condition):
  free_raw      : raw best beam (the fine-tuned model's own output)
  vocab         : the frozen C1 re-ranker (excluded-word variant in OOV)
  auto_current  : frozen gate + raw Free branch (the follow-up's Auto Mode)
  ext_free_*    : the new Free branch standalone, both policies
  auto_ext_*    : frozen gate + new Free branch, both policies

Also reported: Path 1 flag statistics and index efficiency (exact
verifications per projection, wall time), since the AAC target is consumer
hardware. Exact counts x/n, per the briefing.

Usage: python eval_dev.py  (inputs fixed by the plan; writes
reports/oov/oov_dev_results.json)
"""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "followup"))
sys.path.insert(0, str(Path(__file__).parent))

import stage3_gate as sg
import two_mode as tm
import validator as vd
from open_vocab import OpenVocab
from pipeline import POLICIES

BEAMS = {
    "lora_dev": ROOT / "runs" / "whisper_medium_lora_1337" / "beams_dev.jsonl",
    "zeroshot_dev": ROOT / "runs" / "whisper_medium_zeroshot_1337" / "beams_dev.jsonl",
}
OUT = ROOT / "reports" / "oov" / "oov_dev_results.json"
THRESHOLD = sg.PREREGISTERED_THRESHOLD


def _free_words(raw: str, valid: bool, projected_word: str | None) -> dict[str, str]:
    """The new Free branch output under each policy, given one projection."""
    proj = projected_word if projected_word is not None else raw
    return {"project-all": proj, "flag-only": raw if valid else proj}


def evaluate(beams_path: Path, ov: OpenVocab) -> dict:
    rows = [json.loads(line) for line in beams_path.open(encoding="utf-8")]
    n = len(rows)
    clips = []
    proj_times, proj_verified = [], []

    for r in rows:
        beams, ref = r["beams"], r["ref"]
        raw = tm.free_mode(beams)
        check = vd.validate(raw, ov.lex)
        sig_in = tm.best_vocab_similarity(beams)
        sig_oov = tm.best_vocab_similarity(beams, exclude=ref)
        vocab_in = tm.vocab_mode(beams)["word"]
        vocab_oov = tm.rerank_excluding(beams, exclude=ref)["word"]

        t0 = time.perf_counter()
        proj_in = ov.project(beams)
        t1 = time.perf_counter()
        proj_oov = ov.project(beams, exclude=ref)
        t2 = time.perf_counter()
        proj_times.extend([t1 - t0, t2 - t1])
        proj_verified.extend([proj_in["verified"], proj_oov["verified"]])

        free_in = _free_words(raw, check["valid"], proj_in["word"])
        free_oov = _free_words(raw, check["valid"], proj_oov["word"])

        clip = {
            "ref": ref,
            "raw": raw,
            "flagged": not check["valid"],
            "invalid_tokens": check["invalid_tokens"],
            "signal_invocab": round(sig_in, 3),
            "signal_oov": round(sig_oov, 3),
            "systems": {
                "invocab": {
                    "free_raw": raw,
                    "vocab": vocab_in,
                    "auto_current": vocab_in if sig_in >= THRESHOLD else raw,
                    "projection": proj_in["word"],
                    **{f"ext_free_{p}": free_in[p] for p in POLICIES},
                    **{
                        f"auto_ext_{p}": vocab_in if sig_in >= THRESHOLD else free_in[p]
                        for p in POLICIES
                    },
                },
                "oov": {
                    "free_raw": raw,
                    "vocab": vocab_oov,
                    "auto_current": vocab_oov if sig_oov >= THRESHOLD else raw,
                    "projection": proj_oov["word"],
                    **{f"ext_free_{p}": free_oov[p] for p in POLICIES},
                    **{
                        f"auto_ext_{p}": vocab_oov if sig_oov >= THRESHOLD else free_oov[p]
                        for p in POLICIES
                    },
                },
            },
        }
        clips.append(clip)

    system_names = sorted(clips[0]["systems"]["invocab"])
    exact = {
        cond: {
            s: sum(1 for c in clips if c["systems"][cond][s] == c["ref"])
            for s in system_names
        }
        for cond in ("invocab", "oov")
    }
    flagged = [c for c in clips if c["flagged"]]
    return {
        "beams": str(beams_path.relative_to(ROOT)),
        "n": n,
        "threshold": THRESHOLD,
        "exact": exact,
        "path1": {
            "n_flagged": len(flagged),
            "flagged_raw_wrong": sum(1 for c in flagged if c["raw"] != c["ref"]),
            "flagged_raw_correct": sum(1 for c in flagged if c["raw"] == c["ref"]),
        },
        "efficiency": {
            "projections": len(proj_times),
            "verified_mean": round(statistics.mean(proj_verified), 1),
            "verified_p95": sorted(proj_verified)[int(0.95 * (len(proj_verified) - 1))],
            "time_s_mean": round(statistics.mean(proj_times), 3),
            "time_s_p95": round(
                sorted(proj_times)[int(0.95 * (len(proj_times) - 1))], 3
            ),
        },
        "clips": clips,
    }


def main() -> None:
    ov = OpenVocab()
    print(f"lexicon: {len(ov.words)} entries")
    results = {"lexicon_entries": len(ov.words), "runs": {}}
    for label, path in BEAMS.items():
        t0 = time.perf_counter()
        res = evaluate(path, ov)
        res["wall_s"] = round(time.perf_counter() - t0, 1)
        results["runs"][label] = res
        print(f"\n=== {label} (n={res['n']}, wall {res['wall_s']}s) ===")
        for cond in ("invocab", "oov"):
            parts = ", ".join(f"{s} {v}/{res['n']}" for s, v in res["exact"][cond].items())
            print(f"  {cond:8}: {parts}")
        p1 = res["path1"]
        print(
            f"  path1   : flagged {p1['n_flagged']}/{res['n']} "
            f"(raw wrong {p1['flagged_raw_wrong']}, raw correct {p1['flagged_raw_correct']})"
        )
        eff = res["efficiency"]
        print(
            f"  index   : verified mean {eff['verified_mean']} p95 {eff['verified_p95']}; "
            f"time mean {eff['time_s_mean']}s p95 {eff['time_s_p95']}s"
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
