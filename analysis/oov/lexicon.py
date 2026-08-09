"""OOV extension: the CMUdict lexicon in Contribution 1's phoneme representation.

Representation (checked against analysis/contribution1 before writing, per the
briefing): uppercase ARPAbet with stress digits stripped. Scoring elsewhere
uses pronunciation variant 0, exactly like Contribution 1's word_phonemes and
text_phonemes; all variants are parsed and kept so membership and inspection
see the full dictionary. Keys are restricted to ^[a-z']+$, the alphabet that
reranker.norm can produce, so entries like "!exclamation-point" or "a.m." are
excluded (they can never match an ASR output in this pipeline).

The parsed lexicon is cached on disk together with the cmudict package
version; the cache is rebuilt whenever the package version changes.
"""

import json
import re
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path

import cmudict

HERE = Path(__file__).parent
CACHE_PATH = HERE / "cache" / "lexicon.json"
WORD_RE = re.compile(r"^[a-z']+$")
STRESS_RE = re.compile(r"\d")


def _cmudict_version() -> str:
    try:
        return pkg_version("cmudict")
    except PackageNotFoundError:
        return "unknown"


def build() -> dict[str, list[list[str]]]:
    """Parse cmudict into {word: [variant0_phonemes, variant1_phonemes, ...]}."""
    lex: dict[str, list[list[str]]] = {}
    for word, prons in cmudict.dict().items():
        if not WORD_RE.match(word):
            continue
        lex[word] = [[STRESS_RE.sub("", p).upper() for p in pron] for pron in prons]
    return lex


def load(cache_path: Path = CACHE_PATH) -> dict[str, list[list[str]]]:
    """Load the lexicon, using the on-disk cache when its version matches."""
    ver = _cmudict_version()
    if cache_path.exists():
        blob = json.loads(cache_path.read_text(encoding="utf-8"))
        if blob.get("cmudict_version") == ver:
            return blob["lexicon"]
    lex = build()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"cmudict_version": ver, "lexicon": lex}), encoding="utf-8"
    )
    return lex
