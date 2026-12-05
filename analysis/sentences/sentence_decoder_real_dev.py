"""Phase 16 of EXTENSION_PLAN.md: the three decoders on the 28 real development sentences, and the rule that picks one.

Development data only; the test partitions are never read here. The rule was fixed before this script first ran:
  1. On seed 1337 of the chosen data, count the word errors of free decoding, D1 and D2 on the 28 real sentences.
  2. Keep the methods within MARGIN word errors of the fewest.
  3. Of those, take the lowest WER on the 200 joined sequences (tie: D1, then free).
D1 uses the bonus chosen on the run's own sequences, not one tuned on the 28 sentences, which are too few. Seeds 2024
and 42 get the same numbers for the report, but they do not reopen the choice.

Outputs:
  runs/sentences_dev/<run>/real_sentences.jsonl             per sentence outputs
  reports/sentences/sentence_decoder_real_dev_<run>.json    the numbers of one run
  reports/sentences/sentence_decoder_choice.json            the choice

Usage:
  python analysis/sentences/sentence_decoder_real_dev.py decode <run>
  python analysis/sentences/sentence_decoder_real_dev.py choose
"""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "analysis" / "contribution1", ROOT / "analysis" / "sentences"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import reranker as rr
import sentence_decoder as sd
import sentence_dev as dev
from sentence_model_dev import MARGIN, RANDOM, REPORTS, summary_path

from pdsr.metrics.wer_cer import normalize_text, wer
from pdsr.utils.io import read_jsonl

SENTENCES = ROOT / "data" / "processed_sentence_model" / "dev_sentences"
METHODS = ("d1", "free", "d2")  # the order breaks a tie in the rule
CHOICE = REPORTS / "sentence_decoder_choice.json"


def results_path(run: str) -> Path:
    return REPORTS / f"sentence_decoder_real_dev_{run}.json"


def outputs_path(run: str) -> Path:
    return ROOT / "runs" / "sentences_dev" / run / "real_sentences.jsonl"


def decode(run: str) -> None:
    import torch

    print(f"power throttling off: {sd.prefer_speed()}", flush=True)
    dev.RUN = run
    model, processor = dev.load_model()
    words = list(rr.VOCAB)
    rows = []
    for m in read_jsonl(SENTENCES / "manifest.jsonl"):
        torch.cuda.empty_cache()
        y = dev.live_input(SENTENCES / m["audio_path"])
        feats = sd.features(processor, y)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        free = sd.free_text(model, processor, feats)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        _, finished = sd.d1_decode(model, processor, feats, words, bonus=0.0)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        d2 = sd.d2_decode(model, processor, y, words)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        rows.append({
            "audio": Path(m["audio_path"]).stem,
            "ref": m["text"],
            "free": free,
            "d1": {str(lam): " ".join(sd.best_sentence(finished, lam)) for lam in sd.BONUS_GRID},
            "d2": " ".join(d2),
            "seconds": {"free": round(t1 - t0, 3), "d1": round(t2 - t1, 3), "d2": round(t3 - t2, 3)},
        })
        print(f"{len(rows)} {m['text']!r} free={free!r} d2={' '.join(d2)!r}", flush=True)
    out = outputs_path(run)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summarise(run)


def summarise(run: str) -> dict:
    rows = read_jsonl(outputs_path(run))
    joined = json.loads(summary_path(run).read_text(encoding="utf-8"))
    bonus = str(joined["d1_bonus"])
    refs = [r["ref"] for r in rows]
    words = sum(len(normalize_text(r).split()) for r in refs)
    hyps = {"free": [r["free"] for r in rows], "d1": [r["d1"][bonus] for r in rows], "d2": [r["d2"] for r in rows]}
    out = {
        "run": run,
        "sentences": len(rows),
        "words": words,
        "d1_bonus": joined["d1_bonus"],
        "errors": {m: round(wer(refs, hyps[m]) * words / 100) for m in METHODS},
        "wer": {m: round(wer(refs, hyps[m]), 2) for m in METHODS},
        "exact": {
            m: sum(normalize_text(a) == normalize_text(b) for a, b in zip(refs, hyps[m], strict=True)) for m in METHODS
        },
        "seconds_median": {m: round(statistics.median(r["seconds"][m] for r in rows), 3) for m in METHODS},
        "joined_wer": {m: joined[m]["wer"] for m in METHODS},
    }
    results_path(run).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


def pick(real_errors: dict[str, int], joined_wer: dict[str, float], margin: int = MARGIN) -> str:
    """The rule: close to the fewest errors on real sentences, then the lowest WER on the joined sequences."""
    fewest = min(real_errors.values())
    close = [m for m in METHODS if real_errors[m] - fewest <= margin]
    return min(close, key=lambda m: joined_wer[m])  # min keeps the first on a tie, so D1, then free


def choose() -> dict:
    r = json.loads(results_path(RANDOM).read_text(encoding="utf-8"))
    out = {"run": RANDOM, "margin": MARGIN, "errors": r["errors"], "joined_wer": r["joined_wer"],
           "d1_bonus": r["d1_bonus"], "decoder": pick(r["errors"], r["joined_wer"])}
    CHOICE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "decode":
        decode(sys.argv[2])
    elif sys.argv[1] == "choose":
        choose()
    else:
        raise SystemExit(__doc__)
