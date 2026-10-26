"""Build the 60 sentences recorded for Phase 16 (EXTENSION_PLAN.md, option A: each sentence said once in each of four
sessions on different days, as for the word corpus).

This replaces the 60 sentences of the live test (live_sentences.json, Phase 10) as the recording list, because that
list uses only 100 of the 185 words, says "please" 17 times and misses many of the words the analyses of
Contributions 1 and 2 need inside sentences. The live list and its file are kept unchanged for the Phase 10 record.

Design rules, all checked below:
- every word is one of the 185 vocabulary words; 2 to 5 words per sentence; no duplicates;
- short telegraphic phrases of the kind used in AAC (the vocabulary has no "I", "the", "is" or "you");
- lengths 15 x 2, 20 x 3, 15 x 4 and 10 x 5 words (200 words in all, about 20 minutes a session);
- at least 150 of the 185 words used, and no word more than 5 times;
- every word of the 25 most fragile (Chapter 6 ranking), every word the adapted model got wrong (Chapter 7, seed 1337,
  development and test), and both words of the 12 most frequent in-vocabulary confusion pairs (Chapter 5) appear in
  at least one sentence, so Phase 16b can ask whether those findings carry over to sentences.

    python analysis/sentences/build_recording_sentences.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
import reranker as rr

SENTENCES = {
    2: [
        "thirsty now", "no thanks", "sit chair", "good night", "hello sister",
        "sorry brother", "stand up", "push button", "move back", "yes sure",
        "stop music", "love family", "fine thanks", "welcome home", "goodbye friend",
    ],
    3: [
        "close kitchen light", "where mother today", "what time tomorrow", "watch video later", "write name first",
        "open window please", "read message again", "send email today", "pull table corner", "big screen please",
        "take medicine early", "wait twenty minute", "who call yesterday", "which one yours", "that one mine",
        "delete old message", "bathroom floor dirty", "room hot inside", "drink cold water", "battery full soon",
    ],
    4: [
        "bring medicine and water", "tell doctor about pain", "put phone near bed", "phone battery low charge",
        "tired and sad today", "play music low volume", "when mother come home", "how far from here",
        "eight hour sleep yesterday", "okay wait one minute", "front door left side", "find power button there",
        "listen music with friend", "thanks nurse great help", "give father more water",
    ],
    5: [
        "call doctor now pain bad", "walk outside with mother today", "search internet find new music",
        "why computer slow this morning", "print three file and save", "start video turn volume up",
        "hungry but eat food later", "sister call last week again", "clean keyboard and mouse please",
        "volume high turn down please",
    ],
}
LENGTHS = {2: 15, 3: 20, 4: 15, 5: 10}
MAX_USES = 5
MIN_COVERAGE = 150
N_FRAGILE = 25
N_PAIRS = 12


def priority_words() -> dict[str, list[str]]:
    ranking = json.loads((ROOT / "reports/contribution2/degradation_scores.json").read_text(encoding="utf-8"))
    fragile = [r["word"] for r in ranking["ranking"][:N_FRAGILE]]
    clips = json.loads((ROOT / "reports/contribution2/followup_stage4.json").read_text(encoding="utf-8"))["clips"]
    lora_errors = sorted({c["ref"] for c in clips if c["category"] != "MM-correct"})
    pairs = Counter()
    for line in (ROOT / "reports/contribution1/confusion_pairs.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["hyp_in_vocab"] and r["hyp"] != r["true"]:
            pairs[tuple(sorted((r["true"], r["hyp"])))] += 1
    pair_words = sorted({w for p, _ in pairs.most_common(N_PAIRS) for w in p})
    return {"fragile": fragile, "lora_errors": lora_errors, "confusion_pairs": pair_words}


def main():
    vocab = set(rr.VOCAB)
    items = [s for n in SENTENCES for s in SENTENCES[n]]
    for n, group in SENTENCES.items():
        assert len(group) == LENGTHS[n], f"{n}-word sentences: {len(group)}, want {LENGTHS[n]}"
        for s in group:
            assert re.fullmatch(r"[a-z]+( [a-z]+)+", s), s
            assert len(s.split()) == n, f"{s!r} is not {n} words"
            bad = [w for w in s.split() if w not in vocab]
            assert not bad, f"{s!r}: not in the vocabulary: {bad}"
    assert len(set(items)) == len(items), "duplicate sentence"

    uses = Counter(w for s in items for w in s.split())
    over = {w: c for w, c in uses.items() if c > MAX_USES}
    missing = {k: [w for w in v if w not in uses] for k, v in priority_words().items()}
    unused = sorted(vocab - set(uses))
    print(f"{len(items)} sentences, {sum(uses.values())} words, {len(uses)} of 185 distinct")
    print(f"most used: {uses.most_common(8)}")
    print(f"unused ({len(unused)}): {' '.join(unused)}")
    for k, v in missing.items():
        print(f"priority {k} missing: {v}")
    assert not over, f"used more than {MAX_USES} times: {over}"
    assert len(uses) >= MIN_COVERAGE, f"only {len(uses)} distinct words"
    assert not any(missing.values()), "a priority word is missing"

    rows = [{"id": f"R{i:02d}", "text": s, "words": len(s.split())} for i, s in enumerate(items, start=1)]
    out = {
        "note": "Phase 16 recording list (EXTENSION_PLAN.md, option A). Each sentence is recorded once in each of four "
        "sessions on different days. Every word is in the 185-word vocabulary.",
        "sentences": rows,
        "distinct_words": len(uses),
        "unused_words": unused,
    }
    path = Path(__file__).with_name("recording_sentences.json")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    lines = ["Phase 16 recording sentences (option A): 60 sentences, each recorded in four sessions", ""]
    for n in SENTENCES:
        lines.append(f"{n} words ({LENGTHS[n]})")
        lines += [f"{r['id']}  {r['text']}" for r in rows if r["words"] == n]
        lines.append("")
    lines.append(f"Distinct vocabulary words: {len(uses)} of 185. Not used: {', '.join(unused)}")
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.name} and {path.with_suffix('.txt').name}")


if __name__ == "__main__":
    main()
