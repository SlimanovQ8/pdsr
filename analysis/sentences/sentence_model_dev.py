"""Phase 16 of EXTENSION_PLAN.md: development scoring of a sentence model run, and the rule that chooses the training data.

Development data only; the test partitions are never read here. The rule was fixed before training (plan, Phase 16).
Random-order examples are used only if both hold, comparing the two seed 1337 runs:
  1. On the 200 joined random sequences, the lowest WER among free decoding, D1 and D2 is lower with the examples.
  2. On the real development recordings, the examples add at most MARGIN word errors, on the 28 sentences and on the 80
     words alike (free decoding, `pdsr eval`). MARGIN is 3 because the same setup moved by 3 of 80 words between seeds
     on development (6.25% to 10.0%, the augmented word runs). Rule 2 is there because the joined sequences are the same
     kind of audio as the examples, so they favour the examples.

Usage:
  python analysis/sentences/sentence_model_dev.py decode <run>     # the 200 joined sequences through one run
  python analysis/sentences/sentence_model_dev.py choose           # applies the rule, writes the choice
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "analysis" / "sentences"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import sentence_dev as dev

from pdsr.metrics.wer_cer import normalize_text, wer
from pdsr.utils.io import read_jsonl

PLAIN = "whisper_medium_lora_sentences_1337"
RANDOM = "whisper_medium_lora_sentences_random_1337"
MARGIN = 3
REPORTS = ROOT / "reports" / "sentences"
CHOICE = REPORTS / "sentence_model_choice.json"


def summary_path(run: str) -> Path:
    return REPORTS / f"sentence_decoder_dev_results_{run}.json"


def decode(run: str) -> None:
    dev.RUN = run
    dev.OUT = ROOT / "runs" / "sentences_dev" / run
    dev.SUMMARY = summary_path(run)
    dev.OUT.mkdir(parents=True, exist_ok=True)
    dev.decode()
    dev.summarise()


def word_errors(run: str, split: str) -> tuple[int, int]:
    """Word errors and reference words of a run on a development split, from `pdsr eval`."""
    rows = read_jsonl(ROOT / "runs" / run / f"predictions_{split}.jsonl")
    refs, hyps = [r["ref"] for r in rows], [r["hyp"] for r in rows]
    n = sum(len(normalize_text(r).split()) for r in refs)
    return round(wer(refs, hyps) * n / 100), n


def best_joined_wer(summary: dict) -> float:
    return min(summary[k]["wer"] for k in ("free", "d1", "d2"))


def use_examples(
    joined_plain: float,
    joined_random: float,
    sentences_plain: int,
    sentences_random: int,
    words_plain: int,
    words_random: int,
) -> bool:
    """The rule: better on the joined sequences, and not worse beyond MARGIN on the real recordings."""
    return (
        joined_random < joined_plain
        and sentences_random - sentences_plain <= MARGIN
        and words_random - words_plain <= MARGIN
    )


def choose() -> dict:
    facts = {}
    for name, run in (("plain", PLAIN), ("random", RANDOM)):
        summary = json.loads(summary_path(run).read_text(encoding="utf-8"))
        facts[name] = {
            "run": run,
            "joined_best_wer": best_joined_wer(summary),
            "joined_wer": {k: summary[k]["wer"] for k in ("free", "d1", "d2")},
            "joined_fully_right": {k: summary[k]["exact"] for k in ("free", "d1", "d2")},
            "dev_sentences_errors": word_errors(run, "dev_sentences"),
            "dev_words_errors": word_errors(run, "dev_words"),
        }
    plain, random_ = facts["plain"], facts["random"]
    chosen = use_examples(
        plain["joined_best_wer"],
        random_["joined_best_wer"],
        plain["dev_sentences_errors"][0],
        random_["dev_sentences_errors"][0],
        plain["dev_words_errors"][0],
        random_["dev_words_errors"][0],
    )
    out = {"margin": MARGIN, **facts, "use_random_order_examples": chosen}
    CHOICE.parent.mkdir(parents=True, exist_ok=True)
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
