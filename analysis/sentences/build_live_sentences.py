"""Build the fixed list of sentences for the live sentence test in Nutq (IMPROVEMENT_PLAN.md, Phase 10).

Every word must be one of the 185 vocabulary words, so a vocabulary-constrained decoder can in principle get every
sentence right. The vocabulary has no "I", "want", "the", "my", "is", "on", "off" or "you", so the sentences are short
telegraphic phrases of the kind used in AAC. The test order is shuffled once with a fixed seed, so long sentences are
not all at the end of the session. Five practice sentences, not among the 60, are for checking the app before the
session starts.

    python analysis/sentences/build_live_sentences.py
"""

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
import reranker as rr

SEED = 20261019

SENTENCES = [
    # two words
    "water please",
    "help please",
    "call doctor",
    "come here",
    "sit down",
    "open door",
    "close window",
    "turn left",
    "good morning",
    "good night",
    "hello sister",
    "thanks mother",
    "bathroom please",
    "stop now",
    "wait here",
    "charge battery",
    "play music",
    "read message",
    "sleep now",
    "yes please",
    # three words
    "bring water please",
    "call nurse now",
    "bad pain again",
    "turn volume down",
    "open window please",
    "send email today",
    "call father tomorrow",
    "go home now",
    "what time now",
    "where bathroom please",
    "when doctor come",
    "wait five minute",
    "drink cold water",
    "two more please",
    "search internet please",
    "delete this message",
    "watch video later",
    "walk outside today",
    "kitchen floor dirty",
    "love family always",
    # four words
    "nurse bring medicine please",
    "call doctor now please",
    "turn volume up please",
    "put phone near bed",
    "move chair back please",
    "send message mother today",
    "hello friend good morning",
    "music loud turn down",
    "tired sleep bed now",
    "hungry eat food now",
    "kitchen door right side",
    "call back one hour",
    "why stop music now",
    "print this file please",
    "which button start video",
    # five words
    "bring water and food please",
    "call doctor now pain bad",
    "open window please room hot",
    "go back home today please",
    "send email mother and father",
]
PRACTICE = [
    "hello brother",
    "open door please",
    "call sister later",
    "drink water now",
    "turn right here",
]


def check(items):
    vocab = set(rr.VOCAB)
    for s in items:
        bad = [w for w in s.split() if w not in vocab]
        assert not bad, f"{s!r}: not in the vocabulary: {bad}"
        assert re.fullmatch(r"[a-z]+( [a-z]+){1,4}", s), s


def main():
    check(SENTENCES + PRACTICE)
    assert len(SENTENCES) == 60 and len(set(SENTENCES)) == 60
    assert not set(PRACTICE) & set(SENTENCES)
    order = SENTENCES[:]
    random.Random(SEED).shuffle(order)
    rows = [
        {"id": f"S{i:02d}", "text": s, "words": len(s.split())}
        for i, s in enumerate(order, start=1)
    ]
    out = {
        "note": "Live sentence test for Nutq. Test in this order; one take each (one retake only if the take was cut "
        "off by a tap error, and log it). Every word is in the 185-word vocabulary.",
        "seed": SEED,
        "sentences": rows,
        "practice": [
            {"id": f"P{i}", "text": s, "words": len(s.split())}
            for i, s in enumerate(PRACTICE, start=1)
        ],
    }
    path = Path(__file__).with_name("live_sentences.json")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    words = [w for s in SENTENCES for w in s.split()]
    by_len = {n: sum(1 for s in SENTENCES if len(s.split()) == n) for n in range(2, 6)}
    print(
        f"wrote {path.name}: 60 sentences, {len(words)} words, {len(set(words))} distinct; by length {by_len}"
    )


if __name__ == "__main__":
    main()
