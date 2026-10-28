"""Phase 16 of EXTENSION_PLAN.md: the recording plan of the 60 sentences (option A, split S1), fixed before recording.

Reads recording_sentences.json and writes, for each of the four sessions, the order in which the sentences are said
(sessions 1 and 3: R01 to R60; sessions 2 and 4: R60 to R01), the name the speaker saves each recording under, and
its name in the prepared layout. The split is S1: pdsr/data/splits.py unchanged, with the sentence length as the
category. That splitter uses only (session, category, filename) of the prepared layout, so the split is fixed before
anything is recorded; preparation must reproduce the same assignment_sha1.

The speaker saves session s as <folder>/<s>/<words joined by underscores><s as two digits>.wav (for example
1/thirsty_now01.wav). --organize copies those files, unchanged, into the prepared layout
data/raw_sentences/<s>/<length folder>/<words>_<ss>.wav, which pdsr/data/prepare.py reads.

Outputs:
  analysis/sentences/recording_plan.json   (sessions, file names, split, fingerprint)
  analysis/sentences/recording_sessions.txt (the four session sheets, to read from while recording)
  analysis/sentences/recording_sessions.html (the same sheets in a browser: a copy button for each file name and a
      takes counter; built from recording_sessions_template.html)

Usage:
  python analysis/sentences/build_recording_plan.py                     # write the plan
  python analysis/sentences/build_recording_plan.py --organize <folder with 1, 2, 3, 4>
      # after recording: copy the recordings into data/raw_sentences, then check them
  python analysis/sentences/build_recording_plan.py --check data/raw_sentences
      # list missing or unexpected files for the sessions that exist
"""

import argparse
import difflib
import filecmp
import json
import re
import shutil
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
PAGE = HERE / "recording_sessions.html"
TEMPLATE = HERE / "recording_sessions_template.html"
RAW = ROOT / "data" / "raw_sentences"
SESSIONS = (1, 2, 3, 4)
CATEGORY = {2: "two_words", 3: "three_words", 4: "four_words", 5: "five_words"}


def load_sentences() -> list[dict]:
    data = json.loads(SENTENCES.read_text(encoding="utf-8"))
    rows = data["sentences"] if isinstance(data, dict) else data
    return [{"id": r["id"], "text": r["text"]} for r in rows]


def filename(text: str, session: int) -> str:
    """The corpus convention: words joined by underscores, then the session (pdsr/data/prepare.py stem_to_text)."""
    return f"{text.replace(' ', '_')}_{session:02d}.wav"


def recorded_name(text: str, session: int) -> str:
    """The name the speaker saves under: thirsty_now01.wav."""
    return f"{text.replace(' ', '_')}{session:02d}.wav"


def normalise(name: str) -> str:
    """Tolerate case, spaces and an underscore before the session digits."""
    name = name.strip().lower().replace(" ", "_")
    return re.sub(r"_(\d+)\.wav$", r"\1.wav", name)


def build() -> dict:
    sentences = load_sentences()
    assert len(sentences) == 60 and len({s["id"] for s in sentences}) == 60
    assert [s["id"] for s in sentences] == sorted(s["id"] for s in sentences), "list must be in R01 to R60 order"
    rows = []
    for session in SESSIONS:
        order = sentences if session % 2 else sentences[::-1]
        for pos, s in enumerate(order, start=1):
            cat = CATEGORY[len(s["text"].split())]
            rows.append({"session": session, "position": pos, "id": s["id"], "text": s["text"], "category": cat,
                         "recorded_as": f"{session}/{recorded_name(s['text'], session)}",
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
    return {"order": "sessions 1 and 3: R01 to R60; sessions 2 and 4: R60 to R01", "category_rule": "sentence length",
            "split": summary, "recordings": rows}


def write(plan: dict) -> None:
    PLAN.write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    lines = ["Phase 16 recording sessions. Say each sentence in this order and save it under the name shown, in a",
             "folder named after the session (1, 2, 3, 4). Write the number of takes on the sheet (RECORDING_PROTOCOL.md).",
             ""]
    for session in SESSIONS:
        direction = "R01 to R60" if session % 2 else "R60 to R01"
        lines += [f"Session {session} ({direction})", ""]
        for r in (r for r in plan["recordings"] if r["session"] == session):
            lines.append(f"{r['position']:2d}. {r['id']}  {r['text']:<32} {r['recorded_as']:<40} takes: __")
        lines.append("")
    SHEETS.write_text("\n".join(lines), encoding="utf-8")
    write_page(plan)


def write_page(plan: dict) -> None:
    """The session sheets as a page; the copy button copies the name without .wav, as typed when saving."""
    sessions = {}
    for r in plan["recordings"]:
        s = sessions.setdefault(r["session"], {"direction": "R01 to R60" if r["session"] % 2 else "R60 to R01",
                                               "rows": []})
        s["rows"].append({"pos": r["position"], "id": r["id"], "text": r["text"],
                          "length": r["category"].replace("_", " "), "name": Path(r["recorded_as"]).stem})
    page = TEMPLATE.read_text(encoding="utf-8")
    assert page.count("/*DATA*/null") == 1
    PAGE.write_text(page.replace("/*DATA*/null", json.dumps(sessions)), encoding="utf-8")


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


def organize(src: Path, dest: Path = RAW) -> int:
    """Copy the speaker's recordings into the prepared layout; never overwrite a different file."""
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    problems = 0
    for session_dir in sorted(p for p in src.iterdir() if p.is_dir() and p.name.isdigit()):
        s = int(session_dir.name)
        wanted = {normalise(Path(r["recorded_as"]).name): r for r in plan["recordings"] if r["session"] == s}
        seen = set()
        for f in sorted(p for p in session_dir.iterdir() if p.is_file()):
            if f.suffix.lower() != ".wav":
                print(f"not a WAV file (convert it first): {s}/{f.name}")
                problems += 1
                continue
            key = normalise(f.name)
            r = wanted.get(key)
            if r is None:
                close = difflib.get_close_matches(key, list(wanted), n=1)
                hint = f" (closest: {Path(wanted[close[0]]['recorded_as']).name})" if close else ""
                print(f"unknown name: {s}/{f.name}{hint}")
                problems += 1
                continue
            if key in seen:
                print(f"two files for {r['id']} in session {s}: {f.name}")
                problems += 1
                continue
            seen.add(key)
            target = dest / r["path"]
            if target.exists():
                if not filecmp.cmp(f, target, shallow=False):
                    print(f"already there with different audio, not overwritten: {r['path']}")
                    problems += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
        for key in sorted(set(wanted) - seen, key=lambda k: wanted[k]["id"]):
            print(f"missing in session {s}: {wanted[key]['id']} {Path(wanted[key]['recorded_as']).name}")
            problems += 1
    print(f"organize: {problems} problem(s)")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=Path, help="raw sentence folder to compare with the plan")
    ap.add_argument("--organize", type=Path, help="the speaker's folder holding the session folders 1 to 4")
    args = ap.parse_args()
    if args.organize:
        problems = organize(args.organize)
        sys.exit(1 if problems or check(RAW) else 0)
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
