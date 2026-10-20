"""Freeze the sentence decoder for the live session (IMPROVEMENT_PLAN.md, Phase 10).

Reads the development summary written by sentence_dev.py, which already applied the pre-declared rules
(D1's bonus: lowest development WER, tie to the smaller value; design: lower WER, tie to D1), and writes
analysis/sentences/sentence_config.json. The Nutq server reads that file; sentence mode stays off until it
exists. Commit it before the live session.

Usage: python analysis/sentences/freeze_sentence_config.py
"""

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "sentences"))

import sentence_decoder as sd

SUMMARY = ROOT / "reports" / "sentences" / "sentence_decoder_dev_results.json"
OUT = ROOT / "analysis" / "sentences" / "sentence_config.json"


def main():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    cfg = {
        "frozen_on": dt.date.today().isoformat(),
        "design": s["chosen"],
        "d1_bonus": s["d1_bonus"],
        "d1": {"beam": sd.BEAM, "max_words": sd.MAX_WORDS, "bonus_grid": list(sd.BONUS_GRID)},
        "d2": {
            "pause_threshold_db": sd.TOP_DB,
            "frame": sd.FRAME,
            "hop": sd.HOP,
            "min_gap_s": sd.MIN_GAP_S,
            "min_part_s": sd.MIN_PART_S,
            "pad_s": sd.PAD_S,
            "word_scorer": "frozen V1 (analysis/contribution1/vocab_scoring_config.json)",
        },
        "free_baseline": {"beams": sd.FREE_BEAMS, "max_new_tokens": sd.FREE_MAX_TOKENS},
        "run": s["run"],
        "selection_on_development": {
            "sentences": s["sentences"],
            "free_wer": s["free"]["wer"],
            "d1_wer": s["d1"]["wer"],
            "d2_wer": s["d2"]["wer"],
            "rule": "D1 bonus with the lowest WER (tie: smaller); then the lower WER (tie: D1)",
        },
        "design_commits": {"declared": "b5ce6b8", "amendment_and_code": "00854c4"},
        "live_outputs": "IMPROVEMENT_PLAN.md, Phase 10, Live outputs",
        "code": "analysis/sentences/sentence_decoder.py",
    }
    OUT.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(f"frozen: {cfg['design']} (D1 bonus {cfg['d1_bonus']}) -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
