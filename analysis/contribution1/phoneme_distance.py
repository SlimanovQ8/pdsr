"""Weighted phoneme edit distance + 185x185 vocabulary distance matrix,
and a validation check: do the pilot LoRA errors land on phoneme-neighbors?

Distance design (a linguistic prior; speaker-specific error weights come
later from train+dev confusion data):
- substitution: 0.0 identical | 0.3 voicing pair (P/B, T/D, ...) |
  0.5 both vowels | 0.6 consonants sharing place or manner | 1.0 otherwise
- insertion/deletion: 1.0 consonant, 0.7 vowel
- normalized by max(len(a), len(b))
"""

import json
import re
from functools import lru_cache
from pathlib import Path

import cmudict

SCRATCH = Path(__file__).parent
ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
VOCAB = json.loads((SCRATCH / "vocab_phonemes.json").read_text(encoding="utf-8"))
CMU = cmudict.dict()

CONSONANTS = {
    "P": ("bilabial", "stop"), "B": ("bilabial", "stop"), "M": ("bilabial", "nasal"),
    "W": ("bilabial", "approximant"),
    "F": ("labiodental", "fricative"), "V": ("labiodental", "fricative"),
    "TH": ("dental", "fricative"), "DH": ("dental", "fricative"),
    "T": ("alveolar", "stop"), "D": ("alveolar", "stop"), "N": ("alveolar", "nasal"),
    "S": ("alveolar", "fricative"), "Z": ("alveolar", "fricative"),
    "L": ("alveolar", "lateral"), "R": ("alveolar", "approximant"),
    "SH": ("postalveolar", "fricative"), "ZH": ("postalveolar", "fricative"),
    "CH": ("postalveolar", "affricate"), "JH": ("postalveolar", "affricate"),
    "Y": ("palatal", "approximant"),
    "K": ("velar", "stop"), "G": ("velar", "stop"), "NG": ("velar", "nasal"),
    "HH": ("glottal", "fricative"),
}
VOICING_PAIRS = {
    frozenset(p) for p in [("P", "B"), ("T", "D"), ("K", "G"), ("F", "V"),
                           ("TH", "DH"), ("S", "Z"), ("SH", "ZH"), ("CH", "JH")]
}


def sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if frozenset((a, b)) in VOICING_PAIRS:
        return 0.3
    a_c, b_c = a in CONSONANTS, b in CONSONANTS
    if not a_c and not b_c:
        return 0.5  # vowel <-> vowel
    if a_c and b_c:
        pa, ma = CONSONANTS[a]
        pb, mb = CONSONANTS[b]
        if pa == pb or ma == mb:
            return 0.6
    return 1.0


def indel_cost(p: str) -> float:
    return 1.0 if p in CONSONANTS else 0.7


def phoneme_distance(a: list[str], b: list[str]) -> float:
    la, lb = len(a), len(b)
    dp = [[0.0] * (lb + 1) for _ in range(la + 1)]
    for i in range(1, la + 1):
        dp[i][0] = dp[i - 1][0] + indel_cost(a[i - 1])
    for j in range(1, lb + 1):
        dp[0][j] = dp[0][j - 1] + indel_cost(b[j - 1])
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            dp[i][j] = min(
                dp[i - 1][j] + indel_cost(a[i - 1]),
                dp[i][j - 1] + indel_cost(b[j - 1]),
                dp[i - 1][j - 1] + sub_cost(a[i - 1], b[j - 1]),
            )
    return dp[la][lb] / max(la, lb)


@lru_cache(maxsize=4096)
def word_phonemes(word: str) -> tuple[str, ...] | None:
    if word in VOCAB:
        return tuple(VOCAB[word]["phonemes"])
    prons = CMU.get(word.lower())
    if not prons:
        return None
    return tuple(re.sub(r"\d", "", p) for p in prons[0])


def main() -> None:
    words = sorted(VOCAB)
    matrix: dict[str, dict[str, float]] = {}
    for w1 in words:
        p1 = list(word_phonemes(w1))
        row = {}
        for w2 in words:
            if w1 == w2:
                continue
            d = phoneme_distance(p1, list(word_phonemes(w2)))
            if d <= 0.65:  # keep the sparse neighborhood only
                row[w2] = round(d, 3)
        matrix[w1] = dict(sorted(row.items(), key=lambda kv: kv[1]))
    (SCRATCH / "phoneme_distance_matrix.json").write_text(
        json.dumps(matrix, indent=1), encoding="utf-8"
    )
    n_edges = sum(len(r) for r in matrix.values()) // 2
    print(f"sparse matrix: {len(words)} words, {n_edges} pairs at distance <= 0.65")

    for demo in ("one", "turn", "low", "charge"):
        near = list(matrix.get(demo, {}).items())[:5]
        print(f"  nearest to {demo!r}: {near}")

    # Validation: the pilot LoRA errors - is the truth a close neighbor of
    # the (wrong) prediction? That is exactly what a re-ranker would exploit.
    rows = [
        json.loads(line)
        for line in (ROOT / "runs" / "whisper_medium_lora_1337" / "predictions.jsonl").open(
            encoding="utf-8"
        )
    ]
    errors = [r for r in rows if r["wer_per_sample"] > 0]
    print(f"\npilot errors: {len(errors)}")
    rescuable = 0
    for r in errors:
        hyp = re.sub(r"[^a-z ]", "", r["hyp"].lower()).strip()
        hyp_ph = word_phonemes(hyp) if hyp and " " not in hyp else None
        if hyp_ph is None:
            print(f"  {r['ref']!r} <- {r['hyp']!r}: hyp not a single dictionary word")
            continue
        d_truth = phoneme_distance(list(hyp_ph), list(word_phonemes(r["ref"])))
        closer = [
            w for w in words
            if w != r["ref"]
            and phoneme_distance(list(hyp_ph), list(word_phonemes(w))) < d_truth
        ]
        rank = len(closer) + 1
        marker = "RESCUABLE" if rank <= 3 else "hard"
        rescuable += rank <= 3
        print(
            f"  {r['ref']!r} <- {r['hyp']!r}: truth at phoneme distance "
            f"{d_truth:.2f}, rank {rank} among vocab ({marker})"
        )
    print(f"\nrescuable within top-3 phoneme neighbors: {rescuable}/{len(errors)}")


if __name__ == "__main__":
    main()
