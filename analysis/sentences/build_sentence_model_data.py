"""Phase 16 of EXTENSION_PLAN.md: the data of the sentence model, fixed before training.

Run after the sentence recordings are prepared:
  python -m pdsr prepare --raw data/raw_sentences --out data/processed_sentences
  python analysis/sentences/build_sentence_model_data.py

Writes data/processed_sentence_model/ (not committed), one folder per split, whose manifests point at the prepared audio:
  train           592 word recordings and 192 sentence recordings
  train_random    the same, plus 177 random-order examples
  dev             80 word recordings and 28 sentence recordings; chooses the checkpoint
  dev_words, dev_sentences, test_words, test_sentences    the same recordings, scored apart
  random_order/audio    the joined audio

and analysis/sentences/random_order_train.json (committed), which says how each example was built.

The random-order examples teach the model that any word can follow any word: a sentence does not have to mean anything
("video medicine bed"). They are built only from the 592 training word recordings, each used exactly once, so every one
of the 185 words appears and nothing reaches development or test. The lengths follow the mix of the 60 sentences, words
are distinct within an example, and the join is the one the development check uses (sentence_dev.join).
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "analysis" / "sentences"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sentence_dev import GAP_S, SR, join

from pdsr.utils.io import read_json, read_jsonl, sha1_file, write_json, write_jsonl

SEED = 20261106
# One pass through the 592 recordings, in about the mix of the 60 sentences (15, 20, 15 and 10 of 2 to 5 words).
LENGTHS = [2] * 43 + [3] * 60 + [4] * 44 + [5] * 30
MAX_TRIES = 100_000
WORD_SPLIT_SHA1 = "f6080e42c615ed8cc3882a303c97584e1717e22f"

HERE = ROOT / "analysis" / "sentences"
WORDS = ROOT / "data" / "processed"
SENTENCES = ROOT / "data" / "processed_sentences"
MODEL = ROOT / "data" / "processed_sentence_model"
RECORD = HERE / "random_order_train.json"


def deal(
    texts: list[str], lengths: list[int], rng: random.Random, banned: set[str]
) -> list[list[int]]:
    """Use every recording once: shuffle and cut, until no example repeats a word or equals a banned text."""
    assert sum(lengths) == len(texts), f"{sum(lengths)} word slots for {len(texts)} recordings"
    order = list(range(len(texts)))
    for _ in range(MAX_TRIES):
        rng.shuffle(order)
        examples, start = [], 0
        for k in lengths:
            examples.append(order[start : start + k])
            start += k
        words = [[texts[i] for i in e] for e in examples]
        if all(len(set(w)) == len(w) for w in words) and not banned & {" ".join(w) for w in words}:
            return examples
    raise RuntimeError(f"no valid deal in {MAX_TRIES} tries")


def relative(src: Path, split: str, rows: list[dict]) -> list[dict]:
    """The rows of a prepared split, with audio paths relative to a split folder under MODEL."""
    base = src / split
    here = MODEL / "any_split"
    return [
        {**r, "audio_path": Path(os.path.relpath(base / r["audio_path"], here)).as_posix()}
        for r in rows
    ]


def random_order(word_train: list[dict], banned: set[str]) -> tuple[list[dict], list[dict]]:
    """Build the examples: the manifest rows and the record of how each was made."""
    rng = random.Random(SEED)
    lengths = LENGTHS[:]
    rng.shuffle(lengths)
    examples = deal([r["text"] for r in word_train], lengths, rng, banned)
    audio = MODEL / "random_order" / "audio"
    audio.mkdir(parents=True)
    rows, record = [], []
    for n, example in enumerate(examples, start=1):
        chosen = [word_train[i] for i in example]
        clips = [sf.read(WORDS / "train" / r["audio_path"], dtype="float32")[0] for r in chosen]
        gaps = [rng.uniform(*GAP_S) for _ in range(len(chosen) - 1)]
        y, actual = join(clips, gaps)
        sid = f"O{n:03d}"
        path = audio / f"{sid}.wav"
        sf.write(path, y, SR, subtype="PCM_16")
        text = " ".join(r["text"] for r in chosen)
        duration = round(len(y) / SR, 3)
        rows.append(
            {
                "audio_path": f"../random_order/audio/{sid}.wav",
                "text": text,
                "text_raw": sid,
                "category": "random_order",
                "session": 0,
                "duration_s": duration,
                "duration_pretrim_s": duration,
                "sha1": sha1_file(path),
            }
        )
        record.append(
            {
                "id": sid,
                "text": text,
                "words": len(chosen),
                "recordings": [r["audio_path"] for r in chosen],
                "gaps_s": actual,
                "duration_s": duration,
            }
        )
    return rows, record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="replace an existing output folder")
    args = ap.parse_args()

    word_hashes = read_json(WORDS / "split_hashes.json")
    sentence_hashes = read_json(SENTENCES / "split_hashes.json")
    plan = json.loads((HERE / "recording_plan.json").read_text(encoding="utf-8"))
    assert word_hashes["assignment_sha1"] == WORD_SPLIT_SHA1, "the word split changed"
    assert (
        sentence_hashes["assignment_sha1"] == plan["split"]["assignment_sha1"]
    ), "the sentence split is not the frozen one"

    if MODEL.exists():
        if not args.force:
            raise FileExistsError(f"{MODEL} already exists - pass --force to replace it")
        shutil.rmtree(MODEL)
    MODEL.mkdir(parents=True)

    words = {s: read_jsonl(WORDS / s / "manifest.jsonl") for s in ("train", "dev", "test")}
    sents = {s: read_jsonl(SENTENCES / s / "manifest.jsonl") for s in ("train", "dev", "test")}

    # An example must not repeat a listed sentence or a development sequence, by chance.
    listed = json.loads((HERE / "recording_sentences.json").read_text(encoding="utf-8"))
    joined = json.loads((HERE / "dev_sentences.json").read_text(encoding="utf-8"))
    banned = {r["text"] for r in listed["sentences"]} | {r["text"] for r in joined["sentences"]}
    rows, record = random_order(words["train"], banned)

    word_rows = {s: relative(WORDS, s, r) for s, r in words.items()}
    sent_rows = {s: relative(SENTENCES, s, r) for s, r in sents.items()}
    splits = {
        "train": word_rows["train"] + sent_rows["train"],
        "train_random": word_rows["train"] + sent_rows["train"] + rows,
        "dev": word_rows["dev"] + sent_rows["dev"],
        "dev_words": word_rows["dev"],
        "dev_sentences": sent_rows["dev"],
        "test_words": word_rows["test"],
        "test_sentences": sent_rows["test"],
    }
    for name, split_rows in splits.items():
        write_jsonl(MODEL / name / "manifest.jsonl", split_rows)

    # Checks that protect the partitions.
    ids = {name: {r["sha1"] for r in split_rows} for name, split_rows in splits.items()}
    assert not ids["train_random"] & ids["dev"], "training audio in development"
    assert not ids["train_random"] & ids["test_words"], "training audio in the word test"
    assert not ids["train_random"] & ids["test_sentences"], "training audio in the sentence test"
    assert not ids["dev"] & (ids["test_words"] | ids["test_sentences"]), "development audio in test"
    sizes = {name: len(split_rows) for name, split_rows in splits.items()}
    assert sizes == {
        "train": 784,
        "train_random": 961,
        "dev": 108,
        "dev_words": 80,
        "dev_sentences": 28,
        "test_words": 68,
        "test_sentences": 20,
    }, sizes
    used = Counter(path for e in record for path in e["recordings"])
    assert used == Counter(r["audio_path"] for r in words["train"]), "not one pass through training"
    covered = {w for e in record for w in e["text"].split()}
    assert len(covered) == 185, f"{len(covered)} of 185 words"

    body = json.dumps(
        {
            "seed": SEED,
            "gap_s": GAP_S,
            "source": "data/processed/train (592 recordings, each used once)",
            "examples": record,
        },
        indent=1,
    )
    RECORD.write_text(body, encoding="utf-8")
    write_json(
        MODEL / "split_hashes.json",
        {
            "words": word_hashes,
            "sentences": sentence_hashes,
            "random_order": {
                "n": len(record),
                "seed": SEED,
                "record_sha1": hashlib.sha1(body.encode("utf-8")).hexdigest(),
            },
        },
    )
    gaps = sorted(g for e in record for g in e["gaps_s"])
    print(f"splits: {sizes}")
    print(f"random-order examples: {len(record)}, lengths {sorted(Counter(LENGTHS).items())}")
    print(
        f"words covered {len(covered)}; gaps {gaps[0]} to {gaps[-1]} s, "
        f"{sum(g < GAP_S[0] for g in gaps)} of {len(gaps)} shorter than {GAP_S[0]} s for lack of padding"
    )
    print(f"longest example {max(e['duration_s'] for e in record)} s")
    print(f"first examples: {[e['text'] for e in record[:6]]}")


if __name__ == "__main__":
    main()
