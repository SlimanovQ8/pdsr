"""WER / CER under shared normalization (03_EXPERIMENTS.md §3).

Both references and hypotheses are lowercased and stripped of punctuation
before scoring, so casing and punctuation differences between the two model
families never contaminate the comparison.
"""

import re
import string

import jiwer

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")
_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def wer(references: list[str], hypotheses: list[str]) -> float:
    """Corpus-level Word Error Rate as a percentage (one decimal in reports)."""
    refs = [normalize_text(r) for r in references]
    hyps = [normalize_text(h) for h in hypotheses]
    _validate(refs)
    return 100.0 * jiwer.wer(refs, hyps)


def cer(references: list[str], hypotheses: list[str]) -> float:
    """Corpus-level Character Error Rate as a percentage."""
    refs = [normalize_text(r) for r in references]
    hyps = [normalize_text(h) for h in hypotheses]
    _validate(refs)
    return 100.0 * jiwer.cer(refs, hyps)


def wer_per_sample(reference: str, hypothesis: str) -> float:
    """Single-utterance WER percentage, for predictions.jsonl."""
    ref = normalize_text(reference)
    if not ref:
        raise ValueError("empty reference after normalization")
    return 100.0 * jiwer.wer(ref, normalize_text(hypothesis))


def _validate(refs: list[str]) -> None:
    if not refs:
        raise ValueError("no references given")
    empty = [i for i, r in enumerate(refs) if not r]
    if empty:
        raise ValueError(f"references empty after normalization at indices {empty[:5]}")
