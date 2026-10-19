"""Graph-free comparison for the constrained re-ranker, added during thesis revision.

Descriptive only (nothing is tuned): re-runs the frozen re-ranker on the saved beam
lists with the graph switched off (gamma = 0, phonetic projection only) and at the
pre-registered gamma = 1.0, and reports exact matches and how many decisions differ.
Development results reproduce the Phase C tuning check; test results answer what the
graph adds on the frozen test partition (logged as a later analysis, L10).

Inputs: runs/<run>/beams_{dev,test}.jsonl. Prints results only.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import reranker as rr

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"unadapted Whisper": "whisper_medium_zeroshot_1337", "LoRA seed 1337": "whisper_medium_lora_1337"}


def main():
    for split in ("dev", "test"):
        for name, run in RUNS.items():
            rows = [json.loads(l) for l in (ROOT / "runs" / run / f"beams_{split}.jsonl").open(encoding="utf-8")]
            base = sum(rr.norm(r["beams"][0]["text"]) == r["ref"] for r in rows)
            g0 = [rr.rerank(r["beams"], 0.0)["word"] for r in rows]
            g1 = [rr.rerank(r["beams"], 1.0)["word"] for r in rows]
            ex0 = sum(w == r["ref"] for w, r in zip(g0, rows))
            ex1 = sum(w == r["ref"] for w, r in zip(g1, rows))
            diff = sum(a != b for a, b in zip(g0, g1))
            print(f"{split:4s} {name:18s} n={len(rows)}  first beam {base}  graph-free {ex0}  gamma 1.0 {ex1}  "
                  f"decisions that differ {diff}")


if __name__ == "__main__":
    main()
