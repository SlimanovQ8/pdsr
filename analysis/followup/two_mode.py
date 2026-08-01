"""Follow-up Stage 1 and 2: the two-mode decoding layer and OOV simulation.

Modes over a beams file (5 beam candidates per clip from a Whisper run):
  free   : the raw best beam (the fine-tuned model's own output)
  vocab  : the frozen Contribution 1 re-ranker (gamma 1.0), always returns a
           vocabulary word
  auto   : gate scaffold for Stage 3; routes to vocab when the best
           vocabulary candidate is phonetically close to the beams, else free

Stage 2 (OOV simulation): rerank with the clip's true word removed from the
vocabulary, measuring the forced-projection failure mode on real audio.

Usage:
  python two_mode.py verify <beams_test.jsonl> <phaseD_result.json>
  python two_mode.py oov    <beams.jsonl> <out.json>
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))

import phoneme_distance as pd
import reranker as rr

GAMMA = 1.0


def free_mode(beams: list[dict]) -> str:
    return rr.norm(beams[0]["text"])


def vocab_mode(beams: list[dict]) -> dict:
    return rr.rerank(beams, GAMMA)


def best_vocab_similarity(beams: list[dict], exclude: str | None = None) -> float:
    """Gate signal: max over beams and vocabulary of phonetic similarity,
    weighted by beam probability mass (Stage 3 uses a dev-tuned threshold).

    For OOV simulation the clip's true word must be excluded, because a real
    deployment never has the OOV word in its vocabulary."""
    hyps = [rr.norm(b["text"]) for b in beams]
    raw = [b["score"] for b in beams]
    mx = max(raw)
    exp = [math.exp(s - mx) for s in raw]
    probs = [e / sum(exp) for e in exp]
    best = 0.0
    for h, p_ in zip(hyps, probs):
        if not h:
            continue
        for v in rr.VOCAB:
            if v == exclude:
                continue
            s = p_ * rr._sim(h, v)
            if s > best:
                best = s
    return best


def rerank_excluding(beams: list[dict], exclude: str) -> dict:
    """Vocabulary Mode with one word removed: the OOV simulation."""
    hyps = [rr.norm(b["text"]) for b in beams]
    raw = [b["score"] for b in beams]
    mx = max(raw)
    exp = [math.exp(s - mx) for s in raw]
    probs = [e / sum(exp) for e in exp]
    best_word, best_score = None, -1.0
    for v in rr.VOCAB:
        if v == exclude:
            continue
        s = 0.0
        for h, p_ in zip(hyps, probs):
            if not h:
                continue
            s += p_ * rr._sim(h, v) * (1.0 + GAMMA * rr._graph_boost(v, h))
        if s > best_score:
            best_word, best_score = v, s
    return {"word": best_word, "score": round(best_score, 4)}


def cmd_verify(beams_path: Path, phased_path: Path) -> None:
    rows = [json.loads(l) for l in beams_path.open(encoding="utf-8")]
    phased = json.loads(phased_path.read_text(encoding="utf-8"))
    free_ok = sum(1 for r in rows if free_mode(r["beams"]) == r["ref"])
    vocab_ok = sum(1 for r in rows if vocab_mode(r["beams"])["word"] == r["ref"])
    print(f"free mode  : {free_ok}/{len(rows)} exact (expected {phased['baseline_exact']})")
    print(f"vocab mode : {vocab_ok}/{len(rows)} exact (expected {phased['reranked_exact']})")
    assert free_ok == phased["baseline_exact"], "free mode does not reproduce baseline"
    assert vocab_ok == phased["reranked_exact"], "vocab mode does not reproduce Phase D"
    print("VERIFIED: both modes reproduce the frozen Phase D numbers exactly")


def cmd_oov(beams_path: Path, out_path: Path) -> None:
    rows = [json.loads(l) for l in beams_path.open(encoding="utf-8")]
    results = []
    free_ok = 0
    for r in rows:
        free = free_mode(r["beams"])
        forced = rerank_excluding(r["beams"], exclude=r["ref"])
        d = pd.phoneme_distance(
            list(rr.text_phonemes(r["ref"])), list(rr.text_phonemes(forced["word"]))
        )
        free_ok += free == r["ref"]
        results.append(
            {
                "ref": r["ref"],
                "free_mode": free,
                "free_correct": free == r["ref"],
                "vocab_mode_forced_pick": forced["word"],
                "distance_truth_to_pick": round(d, 3),
                "gate_signal_oov": round(best_vocab_similarity(r["beams"], exclude=r["ref"]), 3),
                "gate_signal_invocab": round(best_vocab_similarity(r["beams"]), 3),
            }
        )
    summary = {
        "n": len(rows),
        "free_mode_exact": free_ok,
        "vocab_mode_exact_by_construction": 0,
        "mean_distance_truth_to_forced_pick": round(
            sum(x["distance_truth_to_pick"] for x in results) / len(results), 3
        ),
        "clips": results,
    }
    out_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        f"simulated OOV over {len(rows)} clips: Free Mode keeps {free_ok}/{len(rows)} exact; "
        f"Vocabulary Mode is wrong on all {len(rows)} by construction "
        f"(mean phoneme distance of the forced pick to the truth: "
        f"{summary['mean_distance_truth_to_forced_pick']})"
    )


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "verify":
        cmd_verify(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "oov":
        cmd_oov(Path(sys.argv[2]), Path(sys.argv[3]))
