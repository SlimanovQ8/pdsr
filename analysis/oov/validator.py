"""OOV extension, Path 1: the CMUdict membership validator (flag-not-drop).

A cheap sanity layer on the Free branch: an ASR output whose words are all
real dictionary entries passes; anything containing a non-word (a hallucinated
fragment, a mangled string) is flagged. Nothing is ever dropped: the flag is
carried alongside the output and the fallback policy decides what happens
next (see reports/oov_extension_plan.md section 2, decision 9).

An empty normalized output is treated as invalid: silence in, garbage out is
still not a recognizable English word.
"""

import sys
from pathlib import Path

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))

import reranker as rr


def validate(text: str, lex: dict[str, list[list[str]]]) -> dict:
    """Return {'valid': bool, 'normalized': str, 'invalid_tokens': [str, ...]}."""
    normalized = rr.norm(text)
    tokens = normalized.split()
    invalid = [t for t in tokens if t not in lex]
    return {
        "valid": bool(tokens) and not invalid,
        "normalized": normalized,
        "invalid_tokens": invalid,
    }


def is_valid(text: str, lex: dict[str, list[list[str]]]) -> bool:
    return validate(text, lex)["valid"]
