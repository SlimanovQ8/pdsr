# -*- coding: utf-8 -*-
"""Contribution 1, Phase A+B: build the speaker-specific confusion graph from
train+dev zero-shot errors of both models. Test data is never read here."""

import json
import re
from collections import defaultdict
from pathlib import Path

import cmudict

import phoneme_distance as pd  # groundwork module (same directory)

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
OUTDIR = ROOT / "reports" / "contribution1"
OUTDIR.mkdir(exist_ok=True)
CMU = cmudict.dict()
VOCAB = sorted(pd.VOCAB)
VOCAB_PH = {w: list(pd.word_phonemes(w)) for w in VOCAB}

SOURCES = [
    ("whisper", "runs/whisper_medium_zeroshot_1337", "train"),
    ("whisper", "runs/whisper_medium_zeroshot_1337", "dev"),
    ("wav2vec2", "runs/wav2vec2_large_zeroshot_1337", "train"),
    ("wav2vec2", "runs/wav2vec2_large_zeroshot_1337", "dev"),
]

# --- crude grapheme->ARPABET fallback for non-dictionary strings -------------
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


def g2p_fallback(word: str) -> list[str]:
    phones, i = [], 0
    w = word.lower()
    while i < len(w):
        for dg, ph in DIGRAPHS:
            if w.startswith(dg, i):
                phones.extend(ph)
                i += len(dg)
                break
        else:
            phones.extend(SINGLES.get(w[i], []))
            i += 1
    return phones or ["AH"]


def hyp_phonemes(hyp_norm: str) -> tuple[list[str], bool]:
    """Phonemes for a (possibly multi-word, possibly non-word) hypothesis."""
    phones, fallback = [], False
    for word in hyp_norm.split():
        prons = CMU.get(word)
        if prons:
            phones.extend(re.sub(r"\d", "", p) for p in prons[0])
        else:
            phones.extend(g2p_fallback(word))
            fallback = True
    return phones, fallback


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", text.lower())).strip()


# --- extract error pairs ------------------------------------------------------
pairs = []
totals = defaultdict(int)
for model, run, split in SOURCES:
    for line in (ROOT / run / f"predictions_{split}.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        totals[(model, split)] += 1
        hyp = norm(r["hyp"])
        if hyp == r["ref"]:
            continue
        phones, fb = hyp_phonemes(hyp) if hyp else ([], False)
        d_truth = (
            pd.phoneme_distance(phones, VOCAB_PH[r["ref"]]) if phones else 1.0
        )
        pairs.append(
            {
                "true": r["ref"],
                "hyp": hyp,
                "model": model,
                "split": split,
                "hyp_phonemes": phones,
                "g2p_fallback": fb,
                "dist_to_truth": round(d_truth, 3),
                "hyp_in_vocab": hyp in VOCAB_PH,
            }
        )

with (OUTDIR / "confusion_pairs.jsonl").open("w", encoding="utf-8") as f:
    for row in pairs:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

# --- build the vocab x vocab graph -------------------------------------------
# edge weight w(true -> V): sum of (1 - d(hyp, V)) over errors of `true`,
# restricted to each hypothesis's top-3 vocabulary neighbors.
edges: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(lambda: {
    "weight": 0.0, "count": 0, "whisper": 0, "wav2vec2": 0, "min_dist": 1.0,
}))

for row in pairs:
    if not row["hyp_phonemes"]:
        continue
    dists = sorted(
        ((pd.phoneme_distance(row["hyp_phonemes"], VOCAB_PH[v]), v) for v in VOCAB),
        key=lambda t: t[0],
    )[:3]
    for d, v in dists:
        if d > 0.65 or v == row["true"]:
            continue
        e = edges[row["true"]][v]
        e["weight"] = round(e["weight"] + (1.0 - d), 3)
        e["count"] += 1
        e[row["model"]] += 1
        e["min_dist"] = round(min(e["min_dist"], d), 3)

graph = {t: dict(sorted(vs.items(), key=lambda kv: -kv[1]["weight"])) for t, vs in edges.items()}
(OUTDIR / "confusion_graph.json").write_text(
    json.dumps(graph, indent=1, ensure_ascii=False), encoding="utf-8"
)

# --- stats -------------------------------------------------------------------
n_err = len(pairs)
by_model = defaultdict(int)
fallback_n = sum(1 for p_ in pairs if p_["g2p_fallback"])
in_vocab = sum(1 for p_ in pairs if p_["hyp_in_vocab"])
for p_ in pairs:
    by_model[p_["model"]] += 1
n_edges = sum(len(v) for v in graph.values())
words_covered = len(graph)

close = sum(1 for p_ in pairs if p_["dist_to_truth"] <= 0.5)
print(f"predictions scanned: {sum(totals.values())} | error pairs: {n_err}")
print(f"  whisper errors: {by_model['whisper']} | wav2vec2 errors: {by_model['wav2vec2']}")
print(f"  hyp in vocabulary: {in_vocab} | needed g2p fallback: {fallback_n}")
print(f"  phonetically close to truth (d<=0.5): {close} ({100 * close / n_err:.0f}%)")
print(f"graph: {words_covered}/185 true-words have edges, {n_edges} weighted edges total")

top = sorted(
    ((t, v, e) for t, vs in graph.items() for v, e in vs.items()),
    key=lambda x: -x[2]["weight"],
)[:15]
print("\nstrongest speaker-specific confusion edges (true -> heard-as):")
for t, v, e in top:
    shared = " [BOTH MODELS]" if e["whisper"] and e["wav2vec2"] else ""
    print(f"  {t:14s} -> {v:14s} weight {e['weight']:6.2f} count {e['count']}{shared}")
