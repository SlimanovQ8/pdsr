"""Semantic similarity between reference and hypothesis (03_EXPERIMENTS.md §3).

Mean cosine similarity of sentence embeddings from
``sentence-transformers/all-MiniLM-L6-v2`` — a close stand-in for the SAP
Challenge SemScore (Phukon 2025).
"""

from functools import lru_cache

import numpy as np

from pdsr.metrics.wer_cer import normalize_text

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_ID)


def cosine_similarities(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between two embedding matrices."""
    a_norm = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b_norm = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return (a_norm * b_norm).sum(axis=1)


def semantic_score(references: list[str], hypotheses: list[str]) -> float:
    """Mean reference/hypothesis cosine similarity, 0.000-1.000 scale.

    A hypothesis that is empty *after the shared WER normalization* (empty,
    whitespace, or punctuation-only like Whisper's degenerate ``"..."``)
    contributes 0.0 — consistent with WER/CER, which already score such
    output as a full deletion.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")
    model = _load_model()
    ref_emb = model.encode(list(references), show_progress_bar=False)
    hyp_emb = model.encode(list(hypotheses), show_progress_bar=False)
    sims = cosine_similarities(np.asarray(ref_emb), np.asarray(hyp_emb))
    sims = np.where([normalize_text(h) == "" for h in hypotheses], 0.0, sims)
    return float(np.clip(sims, 0.0, 1.0).mean())
