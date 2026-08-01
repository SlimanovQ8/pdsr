# -*- coding: utf-8 -*-
"""Contribution 2, Phase A — joint-behaviour taxonomy of the two zero-shot systems.

For every dev+test clip, records (true word, whisper hyp, wav2vec2 hyp) and
classifies the pair:
    CC       both correct
    WW-same  both wrong, identical normalized output (shared-error core)
    WW-diff  both wrong, different outputs
    RW-whisper / RW-wav2vec2  exactly one model right (by which one)
A secondary shared-error definition (phonetic equivalence, distance <= 0.2) is
computed alongside. Outputs JSONL + summary JSON for the Phase A reports.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
import cmudict

import phoneme_distance as pd

OUTDIR = ROOT / "reports" / "contribution2"
OUTDIR.mkdir(exist_ok=True)
CMU = cmudict.dict()

RUNS = {
    "whisper": ROOT / "runs" / "whisper_medium_zeroshot_1337",
    "wav2vec2": ROOT / "runs" / "wav2vec2_large_zeroshot_1337",
}
SPLIT_FILES = {"dev": "predictions_dev.jsonl", "test": "predictions.jsonl"}

DIGRAPHS = [
    ("ch", ["CH"]), ("sh", ["SH"]), ("th", ["TH"]), ("ph", ["F"]), ("wh", ["W"]),
    ("ck", ["K"]), ("ng", ["NG"]), ("qu", ["K", "W"]), ("oo", ["UW"]),
    ("ee", ["IY"]), ("ea", ["IY"]), ("ai", ["EY"]), ("ay", ["EY"]),
    ("ou", ["AW"]), ("ow", ["AW"]), ("oi", ["OY"]), ("oy", ["OY"]),
]
SINGLES = {
    "a": ["AE"], "b": ["B"], "c": ["K"], "d": ["D"], "e": ["EH"], "f": ["F"],
    "g": ["G"], "h": ["HH"], "i": ["IH"], "j": ["JH"], "k": ["K"], "l": ["L"],
    "m": ["M"], "n": ["N"], "o": ["AA"], "p": ["P"], "q": ["K"], "r": ["R"],
    "s": ["S"], "t": ["T"], "u": ["AH"], "v": ["V"], "w": ["W"], "x": ["K", "S"],
    "y": ["Y"], "z": ["Z"],
}


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower())).strip()


def g2p(word: str) -> list[str]:
    phones, i = [], 0
    while i < len(word):
        for dg, ph in DIGRAPHS:
            if word.startswith(dg, i):
                phones.extend(ph)
                i += len(dg)
                break
        else:
            phones.extend(SINGLES.get(word[i], []))
            i += 1
    return phones or ["AH"]


def text_phonemes(text: str) -> list[str]:
    phones = []
    for word in text.split():
        prons = CMU.get(word)
        if prons:
            phones.extend(re.sub(r"\d", "", p) for p in prons[0])
        else:
            phones.extend(g2p(word))
    return phones


def load(model: str, split: str) -> dict[str, dict]:
    rows = {}
    path = RUNS[model] / SPLIT_FILES[split]
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        fname = r["audio"].replace("\\", "/").split("/")[-1]
        rows[fname] = r
    return rows


clips = []
for split in ("dev", "test"):
    wh, wv = load("whisper", split), load("wav2vec2", split)
    assert set(wh) == set(wv)
    for fname in sorted(wh):
        ref = wh[fname]["ref"]
        h_w, h_v = norm(wh[fname]["hyp"]), norm(wv[fname]["hyp"])
        ok_w, ok_v = h_w == ref, h_v == ref
        if ok_w and ok_v:
            cat = "CC"
        elif ok_w:
            cat = "RW-whisper"
        elif ok_v:
            cat = "RW-wav2vec2"
        elif h_w == h_v:
            cat = "WW-same"
        else:
            cat = "WW-diff"
        phon_same = False
        if cat == "WW-diff" and h_w and h_v:
            d = pd.phoneme_distance(text_phonemes(h_w), text_phonemes(h_v))
            phon_same = d <= 0.2
        clips.append(
            {
                "file": fname,
                "split": split,
                "ref": ref,
                "whisper": h_w,
                "wav2vec2": h_v,
                "category": cat,
                "phonetically_same_outputs": phon_same or cat == "WW-same",
            }
        )

with (OUTDIR / "taxonomy_clips.jsonl").open("w", encoding="utf-8") as f:
    for c in clips:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

counts = Counter(c["category"] for c in clips)
phon_shared = sum(1 for c in clips if c["phonetically_same_outputs"])
per_word = defaultdict(Counter)
for c in clips:
    per_word[c["ref"]][c["category"]] += 1

word_summary = {
    w: dict(cnt) for w, cnt in sorted(per_word.items())
}
shared_words = sorted(
    [w for w, cnt in per_word.items() if cnt.get("WW-same", 0) > 0]
)

summary = {
    "n_clips": len(clips),
    "clip_counts": dict(counts),
    "phonetically_shared_total": phon_shared,
    "n_words_covered": len(per_word),
    "words_with_WW_same": shared_words,
    "per_word": word_summary,
}
(OUTDIR / "taxonomy_summary.json").write_text(
    json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
)

print(f"clips classified: {len(clips)} (dev 80 + test 68), words covered: {len(per_word)}/185")
for cat in ("CC", "WW-same", "WW-diff", "RW-whisper", "RW-wav2vec2"):
    print(f"  {cat:12s} {counts.get(cat, 0):4d}  ({100 * counts.get(cat, 0) / len(clips):.1f}%)")
print(f"  phonetically-same outputs (incl. WW-same): {phon_shared} ({100 * phon_shared / len(clips):.1f}%)")
print(f"  words with at least one WW-same clip: {len(shared_words)}")
