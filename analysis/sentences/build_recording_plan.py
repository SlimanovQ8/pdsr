"""Phase 16 of EXTENSION_PLAN.md: the recording plan of the 60 sentences (option A, split S1), fixed before recording.

Reads recording_sentences.json and writes, for each of the four sessions, the order in which the sentences are said
and the exact file name of each recording. The split is S1: pdsr/data/splits.py unchanged, with the sentence length
as the category. That splitter uses only (session, category, filename), so fixing the file names now fixes the split
before anything is recorded; preparation must reproduce the same assignment_sha1.

Outputs:
  analysis/sentences/recording_plan.json   (sessions, file names, split, fingerprint)
  analysis/sentences/recording_sessions.txt (the four session sheets, to read from while recording)

Usage:
  python analysis/sentences/build_recording_plan.py                     # write the plan
  python analysis/sentences/build_recording_plan.py --check data/raw_sentences
      # after recording: list missing or unexpected files for the sessions that exist
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pdsr.data.splits import SplitItem, assign_splits, compute_split_hashes

HERE = Path(__file__).resolve().parent
SENTENCES = HERE / "recording_sentences.json"
PLAN = HERE / "recording_plan.json"
SHEETS = HERE / "recording_sessions.txt"
SESSIONS = (1, 2, 3, 4)
ORDER_SEED = 20261027  # session s is shuffled with random.Random(ORDER_SEED + s)
CATEGORY = {2: "two_words", 3: "three_words", 4: "four_words", 5: "five_words"}


def load_sentences() -> list[dict]:
    data = json.loads(SENTENCES.read_text(encoding="utf-8"))
    rows = data["sentences"] if isinstance(data, dict) else data
    return [{"id": r["id"], "text": r["text"]} for r in rows]


def filename(text: str, session: int) -> str:
    """The corpus convention: words joined by underscores, then the session (pdsr/data/prepare.py stem_to_text)."""
    return f"{text.replace(' ', '_')}_{session:02d}.wav"


def build() -> dict:
    sentences = load_sentences()
    assert len(sentences) == 60 and len({s["id"] for s in sentences}) == 60
    rows = []
    for session in SESSIONS:
        order = sentences[:]
        random.Random(ORDER_SEED + session).shuffle(order)
        for pos, s in enumerate(order, start=1):
            cat = CATEGORY[len(s["text"].split())]
            rows.append({"session": session, "position": pos, "id": s["id"], "text": s["text"], "category": cat,
                         "path": f"{session}/{cat}/{filename(s['text'], session)}"})
    items = [SplitItem(r["session"], r["category"], Path(r["path"]).name) for r in rows]
    assignment = assign_splits(items)
    for r, item in zip(rows, items, strict=True):
        r["split"] = assignment[item.key]
    summary = compute_split_hashes(assignment)
    by_split = {sp: [r for r in rows if r["split"] == sp] for sp in ("train", "dev", "test")}
    summary["words"] = {sp: sum(len(r["text"].split()) for r in v) for sp, v in by_split.items()}
    summary["by_length"] = {sp: dict(sorted(Counter(r["category"] for r in v).items())) for sp, v in by_split.items()}
    summary["test_sentences_never_in_training"] = sorted(
        {r["id"] for r in by_split["test"]} - {r["id"] for r in by_split["train"]})
    return {"order_seed": ORDER_SEED, "category_rule": "sentence length", "split": summary, "recordings": rows}


def write(plan: dict) -> None:
    PLAN.write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    lines = ["Phase 16 recording sessions. Say each sentence in this order; save it under the file name shown, in",
             "data/raw_sentences/<session>/<folder>/. Write the number of takes on the sheet (see RECORDING_PROTOCOL.md).",
             ""]
    for session in SESSIONS:
        lines += [f"Session {session}", ""]
        for r in (r for r in plan["recordings"] if r["session"] == session):
            lines.append(f"{r['position']:2d}. {r['id']}  {r['text']:<32} {r['path']:<58} takes: __")
        lines.append("")
    SHEETS.write_text("\n".join(lines), encoding="utf-8")


def check(raw: Path) -> int:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    expected = {r["path"] for r in plan["recordings"]}
    found = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"}
    sessions = {int(p.split("/")[0]) for p in found if p.split("/")[0].isdigit()}
    expected = {p for p in expected if int(p.split("/")[0]) in sessions}
    missing, extra = sorted(expected - found), sorted(found - expected)
    print(f"sessions found: {sorted(sessions)}; expected files {len(expected)}, found {len(found)}")
    for p in missing:
        print(f"missing: {p}")
    for p in extra:
        print(f"unexpected: {p}")
    return 1 if missing or extra else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=Path, help="raw sentence folder to compare with the plan")
    args = ap.parse_args()
    if args.check:
        sys.exit(check(args.check))
    plan = build()
    write(plan)
    s = plan["split"]
    print(f"{s['n_total']} recordings: train {s['n_train']}, dev {s['n_dev']}, test {s['n_test']}; words {s['words']}")
    print(f"by length: {s['by_length']}")
    print(f"test sentences never in training: {s['test_sentences_never_in_training']}")
    print(f"assignment_sha1 {s['assignment_sha1']}")


if __name__ == "__main__":
    main()
