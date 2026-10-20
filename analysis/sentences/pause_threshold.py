"""Choose the pause threshold for D2 and for building the development sentences, from the training clips only.

A pause detector must (a) hear the background at both ends of a single-word clip as silence and (b) keep the
word itself in one part. For each candidate threshold (dB below the clip's peak) this counts the training clips
(592, isolated words) where the merge and drop rules of D2 give exactly one part with at least 0.1 s of
background before and after it. The threshold with the highest count is used; a tie goes to the larger value
(closer to the corpus trimming rule of 40 dB). No sentence is decoded and no development or test clip is read.

Usage: python analysis/sentences/pause_threshold.py
"""

import json
from pathlib import Path

import librosa
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data" / "processed" / "train"
CANDIDATES = (40, 35, 30, 25, 20)
FRAME, HOP, SR = 512, 128, 16_000
MIN_GAP_S, MIN_PART_S, EDGE_S = 0.15, 0.15, 0.1
OUT = ROOT / "analysis" / "sentences" / "pause_threshold.json"


def parts(y, top_db):
    iv = librosa.effects.split(y, top_db=top_db, frame_length=FRAME, hop_length=HOP)
    merged = []
    for a, b in iv:
        if merged and a - merged[-1][1] < MIN_GAP_S * SR:
            merged[-1][1] = int(b)
        else:
            merged.append([int(a), int(b)])
    return [(a, b) for a, b in merged if b - a >= MIN_PART_S * SR]


def main():
    rows = [
        json.loads(x) for x in (TRAIN / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    clips = [sf.read(TRAIN / r["audio_path"], dtype="float32")[0] for r in rows]
    result = {}
    for db in CANDIDATES:
        one = edges = good = 0
        for y in clips:
            p = parts(y, db)
            is_one = len(p) == 1
            has_edges = bool(p) and p[0][0] >= EDGE_S * SR and len(y) - p[-1][1] >= EDGE_S * SR
            one += is_one
            edges += has_edges
            good += is_one and has_edges
        result[db] = {
            "one_part": one,
            "background_both_edges": edges,
            "both": good,
            "n": len(clips),
        }
        print(
            f"{db} dB: one part {one}, background at both edges {edges}, both {good} of {len(clips)}"
        )
    best = max(result.values(), key=lambda r: r["both"])["both"]
    chosen = max(db for db in CANDIDATES if result[db]["both"] == best)
    OUT.write_text(
        json.dumps(
            {
                "candidates_db": CANDIDATES,
                "rule": __doc__.split("\n\n")[1].replace("\n", " "),
                "counts": result,
                "chosen_db": chosen,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print("chosen", chosen, "dB")


if __name__ == "__main__":
    main()
