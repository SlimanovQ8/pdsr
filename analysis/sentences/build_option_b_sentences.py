"""Write the sentence list for Phase 16, option B (EXTENSION_PLAN.md): about 150 varied sentences, each recorded in
two sessions and split by sentence, so test sentences are never heard in training.

Rules, checked below: every word is one of the 185 vocabulary words; 2 to 5 words per sentence; no sentence repeats
one of the 60 live sentences or the 5 practice sentences; no duplicates. The script prints which vocabulary words the
list never uses, so coverage can be checked.

    python analysis/sentences/build_option_b_sentences.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
import reranker as rr

TWO = [
    "thirsty now", "hungry again", "goodbye friend", "welcome home", "sorry brother",
    "hello mother", "thanks nurse", "loud music", "stand up", "push button",
    "pull door", "save file", "clean table", "finish later", "listen please",
    "write name", "show screen", "take medicine", "quiet please", "run fast",
    "walk slow", "eat early", "stop camera", "done here", "sleep early",
    "drink more", "fine thanks", "yes sure", "no thanks", "go outside",
]

THREE = [
    "where phone now", "who call yesterday", "how far home", "what name please", "room hot now",
    "turn light up", "close door please", "screen dark again", "volume high now", "charge phone now",
    "phone battery low", "right button please", "bathroom floor dirty", "print file now", "save this file",
    "send video brother", "read email again", "write message sister", "search doctor name", "play music again",
    "stop music please", "sit near window", "small chair please", "move chair near", "bed down please",
    "back pain again", "sad today again", "water empty now", "nurse come soon", "mother come tomorrow",
    "brother call later", "five more minute", "wait ten minute", "nine minute more", "new phone please",
    "old phone slow", "six more please", "internet slow today", "close bathroom door", "give medicine now",
    "which one yours", "that one mine", "delete old message", "where power button", "sit there please",
]

FOUR = [
    "call mother back tomorrow", "nurse help bathroom please", "doctor come back tomorrow", "open email from doctor",
    "send video sister today", "write email doctor today", "print two file please", "delete video from phone",
    "play music low volume", "watch video with brother", "listen music with friend", "walk outside with father",
    "move bed near wall", "put chair corner please", "bring medicine and water", "give mother water please",
    "tell doctor about pain", "pain left side again", "thirsty water cold please", "close window room cold",
    "good morning nurse thanks", "good night love always", "hello doctor good morning", "goodbye friend come again",
    "welcome back home brother", "sorry late again today", "okay wait one minute", "okay no thanks full",
    "when mother come home", "who send this message", "why computer slow today", "which button save file",
    "start computer open email", "find mouse near keyboard", "clean screen and keyboard", "sleep one more hour",
    "wait twenty minute more", "doctor come this month", "first email this morning", "big screen easy read",
    "pull chair near table", "tired but sleep hard", "one hundred email today", "eight morning walk outside",
    "seven hour sleep yesterday",
]

FIVE = [
    "room dark please more light", "write email doctor and send", "start computer and play music",
    "move chair near window please", "call father back later please", "tell nurse about pain please",
    "happy family come home today", "walk outside with mother today", "good morning doctor thanks again",
    "hello friend welcome come inside", "goodbye brother call tomorrow please", "thanks nurse great help today",
    "sorry mother home late again", "what time take medicine please", "which video play first please",
    "why internet slow this morning", "how far bathroom from room", "find mouse and keyboard please",
    "search internet find new music", "read three message from sister", "clean kitchen table and floor",
    "sleep hard because pain bad", "put water near bed please", "hungry but food cold again",
    "that chair mine this yours", "close front door cold outside", "never delete video from camera",
    "four new message from father", "phone battery fifty charge now", "call sister last week again",
]

PART = {2: TWO, 3: THREE, 4: FOUR, 5: FIVE}


def main():
    vocab = set(rr.VOCAB)
    live = json.loads((ROOT / "analysis/sentences/live_sentences.json").read_text(encoding="utf-8"))
    taken = {r["text"] for r in live["sentences"] + live["practice"]}
    items = [s for n in PART for s in PART[n]]
    for n, group in PART.items():
        for s in group:
            assert len(s.split()) == n, f"{s!r} is not {n} words"
            bad = [w for w in s.split() if w not in vocab]
            assert not bad, f"{s!r}: not in the vocabulary: {bad}"
            assert re.fullmatch(r"[a-z]+( [a-z]+)+", s), s
    assert len(items) == len(set(items)), "duplicate sentence"
    clash = sorted(set(items) & taken)
    assert not clash, f"already in the live list: {clash}"

    used = {w for s in items for w in s.split()}
    unused = sorted(vocab - used)
    lines = [
        "Phase 16, option B: sentence list (EXTENSION_PLAN.md)",
        f"{len(items)} sentences; every word is one of the 185 vocabulary words; none is one of the 60 live sentences.",
        "Record each sentence once in session 1 and once in session 2, on different days.",
        "",
    ]
    k = 1
    for n, group in PART.items():
        lines.append(f"{n} words ({len(group)})")
        for s in group:
            lines.append(f"B{k:03d}  {s}")
            k += 1
        lines.append("")
    lines.append(f"Vocabulary words used: {len(used)} of 185.")
    if unused:
        lines.append("Not used: " + ", ".join(unused))
    out = Path(__file__).with_name("option_b_sentences.txt")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.name}: {len(items)} sentences, {len(used)} of 185 words used; unused: {unused}")


if __name__ == "__main__":
    main()
