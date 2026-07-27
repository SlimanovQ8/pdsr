"""Contribution 1, Phase C — the constrained noisy-channel re-ranker.

Standalone module: takes Whisper beam candidates and returns the vocabulary
word they most plausibly encode, using (a) phoneme similarity and (b) the
speaker-specific confusion graph. Zero additional training.

Score for each vocabulary word V given beams {(h_i, s_i)}:

    score(V) = sum_i  p_i * sim(h_i, V) * (1 + gamma * g(V, h_i))

where p_i = softmax(s_i) over the beam scores, sim = 1 - phoneme_distance,
and g(V, h) is the (max-normalized) confusion-graph edge weight from V to the
vocabulary word nearest to h — "when this speaker says V, systems tend to
hear things like h". gamma is the graph strength, tuned on DEV ONLY.

CLI:
    python reranker.py tune  <beams_dev.jsonl>            # grid-search gamma
    python reranker.py apply <beams.jsonl> <gamma> <out>  # write reranked preds
"""

import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cmudict

import phoneme_distance as pd

HERE = Path(__file__).parent
ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
GRAPH = json.loads(
    (ROOT / "reports" / "contribution1" / "confusion_graph.json").read_text(encoding="utf-8")
)
VOCAB = sorted(pd.VOCAB)
VOCAB_PH = {w: list(pd.word_phonemes(w)) for w in VOCAB}
CMU = cmudict.dict()
MAX_EDGE = max(e["weight"] for vs in GRAPH.values() for e in vs.values())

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


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", text.lower())).strip()


def _g2p(word: str) -> list[str]:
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


@lru_cache(maxsize=16384)
def text_phonemes(text: str) -> tuple[str, ...]:
    phones = []
    for word in text.split():
        prons = CMU.get(word)
        if prons:
            phones.extend(re.sub(r"\d", "", p) for p in prons[0])
        else:
            phones.extend(_g2p(word))
    return tuple(phones)


@lru_cache(maxsize=65536)
def _sim(hyp: str, vocab_word: str) -> float:
    d = pd.phoneme_distance(list(text_phonemes(hyp)), VOCAB_PH[vocab_word])
    return max(0.0, 1.0 - d)


@lru_cache(maxsize=16384)
def _nearest_vocab(hyp: str) -> str | None:
    best_d, best_w = 1.0, None
    hp = list(text_phonemes(hyp))
    for w in VOCAB:
        d = pd.phoneme_distance(hp, VOCAB_PH[w])
        if d < best_d:
            best_d, best_w = d, w
    return best_w if best_d <= 0.65 else None


def _graph_boost(vocab_word: str, hyp: str) -> float:
    """Normalized edge weight V -> nearest-vocab(hyp); 0 when no edge."""
    anchor = _nearest_vocab(hyp)
    if anchor is None:
        return 0.0
    if anchor == vocab_word:  # hypothesis sits on V itself — full endorsement
        return 1.0
    edge = GRAPH.get(vocab_word, {}).get(anchor)
    return (edge["weight"] / MAX_EDGE) if edge else 0.0


def rerank(beams: list[dict], gamma: float) -> dict:
    """Return {'word', 'trace'} — the vocabulary word best explaining the beams."""
    hyps = [norm(b["text"]) for b in beams]
    raw = [b["score"] for b in beams]
    mx = max(raw)
    exp = [math.exp(s - mx) for s in raw]
    probs = [e / sum(exp) for e in exp]

    best_word, best_score, trace = None, -1.0, []
    for v in VOCAB:
        s = 0.0
        for h, p_ in zip(hyps, probs):
            if not h:
                continue
            s += p_ * _sim(h, v) * (1.0 + gamma * _graph_boost(v, h))
        if s > best_score:
            best_word, best_score = v, s
    for h, p_ in zip(hyps, probs):
        trace.append({"beam": h, "p": round(p_, 3), "sim_to_pick": round(_sim(h, best_word), 3) if h else 0})
    return {"word": best_word, "score": round(best_score, 4), "trace": trace}


def evaluate_file(beams_path: Path, gamma: float) -> dict:
    rows = [json.loads(line) for line in beams_path.open(encoding="utf-8")]
    n = len(rows)
    base_exact = sum(1 for r in rows if norm(r["beams"][0]["text"]) == r["ref"])
    rr_exact, preds = 0, []
    for r in rows:
        out = rerank(r["beams"], gamma)
        rr_exact += out["word"] == r["ref"]
        preds.append({"ref": r["ref"], "baseline": norm(r["beams"][0]["text"]), "reranked": out["word"]})
    return {
        "n": n,
        "gamma": gamma,
        "baseline_exact": base_exact,
        "reranked_exact": rr_exact,
        "baseline_acc": round(100 * base_exact / n, 1),
        "reranked_acc": round(100 * rr_exact / n, 1),
        "preds": preds,
    }


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "tune":
        beams_path = Path(sys.argv[2])
        print(f"tuning gamma on {beams_path.name} (dev only)")
        for gamma in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
            r = evaluate_file(beams_path, gamma)
            print(
                f"  gamma={gamma:<4} baseline {r['baseline_exact']}/{r['n']} "
                f"({r['baseline_acc']}%)  -> reranked {r['reranked_exact']}/{r['n']} "
                f"({r['reranked_acc']}%)"
            )
    elif cmd == "apply":
        beams_path, gamma, out_path = Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
        r = evaluate_file(beams_path, gamma)
        out_path.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
        print(
            f"{beams_path.name}: baseline {r['baseline_acc']}% -> reranked "
            f"{r['reranked_acc']}% (gamma={gamma}) -> {out_path}"
        )


if __name__ == "__main__":
    main()
