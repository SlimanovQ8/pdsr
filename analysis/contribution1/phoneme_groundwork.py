"""Contribution groundwork: CMUdict coverage, phoneme representations, and
articulatory grouping for the 185-word vocabulary. CPU only."""

import json
import re
from pathlib import Path

import cmudict

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
OUT = Path(__file__).parent / "vocab_phonemes.json"

CMU = cmudict.dict()

# ARPABET consonant -> (place, manner); vowels handled separately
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


def strip_stress(phone: str) -> str:
    return re.sub(r"\d", "", phone)


def phonemes(word: str) -> list[str] | None:
    prons = CMU.get(word.lower())
    if not prons:
        return None
    return [strip_stress(p) for p in prons[0]]


def articulatory_profile(phones: list[str]) -> dict:
    initial = phones[0]
    if initial in CONSONANTS:
        place, manner = CONSONANTS[initial]
    else:
        place, manner = "vowel", "vowel"
    n_vowels = sum(1 for p in phones if p not in CONSONANTS)
    return {
        "initial_phone": initial,
        "initial_place": place,
        "initial_manner": manner,
        "n_phonemes": len(phones),
        "n_vowels": n_vowels,
        "vowel_ratio": round(n_vowels / len(phones), 2),
        "has_fricative": any(
            CONSONANTS.get(p, ("", ""))[1] in ("fricative", "affricate") for p in phones
        ),
        "has_cluster": _has_consonant_cluster(phones),
    }


def _has_consonant_cluster(phones: list[str]) -> bool:
    run = 0
    for p in phones:
        if p in CONSONANTS:
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False


def main() -> None:
    words = set()
    for split in ("train", "dev", "test"):
        manifest = ROOT / "data" / "processed" / split / "manifest.jsonl"
        for line in manifest.open(encoding="utf-8"):
            words.add(json.loads(line)["text"])
    words = sorted(words)

    vocab = {}
    missing = []
    for w in words:
        ph = phonemes(w)
        if ph is None:
            missing.append(w)
            continue
        vocab[w] = {"phonemes": ph, **articulatory_profile(ph)}

    OUT.write_text(json.dumps(vocab, indent=1), encoding="utf-8")

    print(f"vocabulary: {len(words)} words")
    print(f"CMUdict coverage: {len(vocab)}/{len(words)}")
    print(f"missing from CMUdict: {missing}")
    from collections import Counter

    manners = Counter(v["initial_manner"] for v in vocab.values())
    places = Counter(v["initial_place"] for v in vocab.values())
    print("initial manner distribution:", dict(manners.most_common()))
    print("initial place distribution:", dict(places.most_common()))
    print(f"words with fricatives: {sum(1 for v in vocab.values() if v['has_fricative'])}")
    print(f"words with consonant clusters: {sum(1 for v in vocab.values() if v['has_cluster'])}")


if __name__ == "__main__":
    main()
