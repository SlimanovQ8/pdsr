"""Results of a live sentence session (IMPROVEMENT_PLAN.md, Phase 10, Live outputs).

Reads the text log the Nutq server wrote (runs/live_sentences/<session>.jsonl; no audio exists). For each
test sentence the last take counts: a retake (for a tap error) replaces the earlier take, and the number of
retakes is reported. Practice takes are ignored.

Primary: WER and sentences fully right for the frozen decoder against free decoding on the same takes, with a
paired 95% bootstrap interval that resamples sentences (10,000 resamples, seed 20261021). Secondary: the
other design (logged on every take, exploratory), results by sentence length, latency.

Usage: python analysis/sentences/live_results.py <session>
"""

import json
import sys
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pdsr.metrics.wer_cer import normalize_text

LOG_DIR = ROOT / "runs" / "live_sentences"
LIST = ROOT / "analysis" / "sentences" / "live_sentences.json"
OUT_DIR = ROOT / "reports" / "sentences"
RESAMPLES, SEED = 10_000, 20261021


def errors(ref: str, hyp: str) -> tuple[int, int]:
    """(word edits, reference words) for one sentence, under the report's normaliser."""
    r, h = normalize_text(ref), normalize_text(hyp)
    n = len(r.split())
    if not h:  # nothing recognised: every reference word is a deletion
        return n, n
    out = jiwer.process_words(r, h)
    return out.substitutions + out.deletions + out.insertions, n


def system_stats(rows, key) -> dict:
    e = np.array([errors(r["reference"], key(r))[0] for r in rows])
    n = np.array([errors(r["reference"], key(r))[1] for r in rows])
    right = np.array([normalize_text(r["reference"]) == normalize_text(key(r)) for r in rows])
    return {
        "wer": round(100 * e.sum() / n.sum(), 2),
        "exact": int(right.sum()),
        "n": len(rows),
        "_e": e,
        "_n": n,
        "_right": right,
    }


def paired_ci(a: dict, b: dict) -> dict:
    """Bootstrap of (b minus a) for WER points and sentences fully right, resampling sentences."""
    rng = np.random.default_rng(SEED)
    k = len(a["_e"])
    idx = rng.integers(0, k, size=(RESAMPLES, k))
    n = a["_n"][idx].sum(axis=1)
    d_wer = 100 * (b["_e"][idx].sum(axis=1) - a["_e"][idx].sum(axis=1)) / n
    d_right = b["_right"][idx].sum(axis=1).astype(int) - a["_right"][idx].sum(axis=1).astype(int)

    def ci(x):
        return [round(float(np.percentile(x, 2.5)), 2), round(float(np.percentile(x, 97.5)), 2)]

    return {
        "wer_points": round(b["wer"] - a["wer"], 2),
        "wer_points_ci95": ci(d_wer),
        "exact": b["exact"] - a["exact"],
        "exact_ci95": ci(d_right),
    }


def public(s: dict) -> dict:
    return {k: v for k, v in s.items() if not k.startswith("_")}


def main(session: str) -> dict:
    lines = [
        json.loads(x)
        for x in (LOG_DIR / f"{session}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    order = [r["id"] for r in json.loads(LIST.read_text(encoding="utf-8"))["sentences"]]
    takes = [x for x in lines if x.get("mode") == "test"]
    last, count = {}, {}
    for x in takes:
        last[x["item"]] = x
        count[x["item"]] = count.get(x["item"], 0) + 1
    rows = [last[i] for i in order if i in last]
    missing = [i for i in order if i not in last]
    configs = sorted({x.get("config_sha1") for x in rows})
    design = rows[0]["design"]
    other = "D2" if design == "D1" else "D1"
    frozen = system_stats(rows, lambda r: r["text"] or "")
    free = system_stats(rows, lambda r: r["free"] or "")
    alt = system_stats(rows, lambda r: (r.get("outputs") or {}).get(other, ""))
    by_len = {}
    for k in sorted({len(r["reference"].split()) for r in rows}):
        sub = [r for r in rows if len(r["reference"].split()) == k]
        by_len[str(k)] = {
            "n": len(sub),
            design: public(system_stats(sub, lambda r: r["text"] or "")),
            "free": public(system_stats(sub, lambda r: r["free"] or "")),
            other: public(system_stats(sub, lambda r: (r.get("outputs") or {}).get(other, ""))),
        }
    ms = np.array([r["ms"] for r in rows])
    out = {
        "session": session,
        "sentences_logged": len(rows),
        "missing": missing,
        "retaken_sentences": sorted(i for i, c in count.items() if c > 1),
        "config_sha1": configs,
        "design": design,
        "primary": {
            design: public(frozen),
            "free": public(free),
            "difference": paired_ci(free, frozen),
        },
        "secondary": {other: public(alt), "by_length": by_len},
        "latency_ms": {
            "median": int(np.median(ms)),
            "p90": int(np.percentile(ms, 90)),
            "max": int(ms.max()),
        },
        "takes": [
            {
                "id": r["item"],
                "reference": r["reference"],
                design: r["text"],
                "free": r["free"],
                other: (r.get("outputs") or {}).get(other, ""),
                "ms": r["ms"],
            }
            for r in rows
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"live_results_{session}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "sentences_logged",
                    "missing",
                    "retaken_sentences",
                    "primary",
                    "latency_ms",
                )
            },
            indent=1,
        )
    )
    return out


if __name__ == "__main__":
    main(sys.argv[1])
