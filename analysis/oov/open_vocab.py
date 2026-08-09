"""OOV extension, Path 2: open-vocabulary projection over the CMUdict lexicon.

Contribution 1's re-ranker score, unchanged, over a grown node set:

    score(V) = sum_i p_i * sim(h_i, V) * (1 + gamma * boost(V, h_i))

where p_i = softmax over beam scores, sim = max(0, 1 - phoneme_distance), and
boost is the speaker confusion-graph endorsement. Nodes outside the 185-word
vocabulary have no graph row and cannot be an anchor, so their boost is 0 by
construction; the formula and gamma = 1.0 are exactly Contribution 1's.

Candidate index (efficiency device only, pre-registered in
reports/oov_extension_plan.md section 2, decision 5): the 185 vocabulary words
are always scored exactly (they are the only nodes with graph boosts), then
lexicon candidates are verified with the exact distance in ascending order of
an admissible lower bound

    LB = max(0, 0.7*max_len - 0.4*min_len - 0.3*bag) / max_len

(bag = phoneme multiset intersection; matches cost 0 and are capped by bag,
non-identical substitutions cost at least 0.3, indels at least 0.7).
Verification stops once the best exact score strictly exceeds 1 - LB_next,
which upper-bounds every unverified candidate's score (probabilities sum to
1, sim <= 1 - LB, boost = 0 outside the vocabulary); the strict inequality
means no unverified candidate can even tie. The index therefore cannot
change which word wins; a regression test asserts equality with brute force.

Ties are broken alphabetically, mirroring Contribution 1's iteration order.
Homophones (e.g. knight/night share a pronunciation) are genuine ties and
resolve alphabetically; no frequency prior is added (plan decision 4).

Leave-word-out (`exclude`): the excluded word stays in the lexicon but loses
every speaker-graph privilege (its row, and anchor eligibility), exactly what
a real OOV word would have (plan decision 7).
"""

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(Path(__file__).parent))

import lexicon as lx
import phoneme_distance as pd
import reranker as rr

GAMMA = 1.0


def beam_probs(beams: list[dict]) -> tuple[list[str], list[float]]:
    """Normalized hypotheses and softmax probabilities, exactly as in C1."""
    hyps = [rr.norm(b["text"]) for b in beams]
    raw = [b["score"] for b in beams]
    mx = max(raw)
    exp = [math.exp(s - mx) for s in raw]
    total = sum(exp)
    return hyps, [e / total for e in exp]


@lru_cache(maxsize=65536)
def _nearest_vocab(hyp: str, exclude: str | None) -> str | None:
    """C1's anchor rule with optional leave-word-out exclusion."""
    best_d, best_w = 1.0, None
    hp = list(rr.text_phonemes(hyp))
    for w in rr.VOCAB:
        if w == exclude:
            continue
        d = pd.phoneme_distance(hp, rr.VOCAB_PH[w])
        if d < best_d:
            best_d, best_w = d, w
    return best_w if best_d <= 0.65 else None


def graph_boost(word: str, hyp: str, exclude: str | None = None) -> float:
    """C1's endorsement with the excluded word stripped of graph privileges."""
    if word == exclude:
        return 0.0
    anchor = _nearest_vocab(hyp, exclude)
    if anchor is None:
        return 0.0
    if anchor == word:
        return 1.0
    edge = rr.GRAPH.get(word, {}).get(anchor)
    return (edge["weight"] / rr.MAX_EDGE) if edge else 0.0


class OpenVocab:
    """The extended projection: 185-word graph nodes + the CMUdict lexicon."""

    def __init__(self, lex: dict[str, list[list[str]]] | None = None) -> None:
        self.lex = lex if lex is not None else lx.load()
        self.words: list[str] = sorted(self.lex)
        self.vocab_set = set(rr.VOCAB)
        # Variant 0 for scoring (plan decision 2); the 185 vocabulary words
        # keep C1's exact phoneme lists so continuity is guaranteed.
        self.prons: list[list[str]] = [
            rr.VOCAB_PH[w] if w in self.vocab_set else self.lex[w][0]
            for w in self.words
        ]
        inventory = sorted({p for pron in self.prons for p in pron})
        self.ph_index = {p: i for i, p in enumerate(inventory)}
        self.lengths = np.array([len(p) for p in self.prons], dtype=np.int16)
        self.counts = np.zeros((len(self.words), len(inventory)), dtype=np.uint8)
        for i, pron in enumerate(self.prons):
            for p in pron:
                self.counts[i, self.ph_index[p]] += 1

    def lower_bounds(self, hyp_ph: tuple[str, ...]) -> np.ndarray:
        """Admissible LB of the normalized distance to every lexicon entry."""
        # int32: a repetition-loop hallucination can exceed 255 of one phoneme,
        # and a wrapped count would inflate the LB past the true distance
        q = np.zeros(len(self.ph_index), dtype=np.int32)
        for p in hyp_ph:
            if p in self.ph_index:
                q[self.ph_index[p]] += 1
        bag = np.minimum(self.counts, q).sum(axis=1).astype(np.float64)
        lq = float(len(hyp_ph))
        lens = self.lengths.astype(np.float64)
        mx = np.maximum(lens, lq)
        mn = np.minimum(lens, lq)
        return np.maximum((0.7 * mx - 0.4 * mn - 0.3 * bag) / mx, 0.0)

    def _pair_score(
        self,
        word: str,
        word_ph: list[str],
        pairs: list[tuple[str, float]],
        hyp_ph: dict[str, tuple[str, ...]],
        exclude: str | None,
        gamma: float,
        with_boost: bool,
    ) -> float:
        s = 0.0
        for h, p_ in pairs:
            d = pd.phoneme_distance(list(hyp_ph[h]), word_ph)
            sim = max(0.0, 1.0 - d)
            if sim == 0.0:
                continue
            if with_boost:
                s += p_ * sim * (1.0 + gamma * graph_boost(word, h, exclude))
            else:
                s += p_ * sim
        return s

    def project(
        self, beams: list[dict], exclude: str | None = None, gamma: float = GAMMA
    ) -> dict:
        """Best-scoring real word for the beam list, with an exactness proof.

        Returns {'word', 'score', 'verified', 'trace'}; word is None when every
        beam normalizes to the empty string.
        """
        hyps, probs = beam_probs(beams)
        pairs = [(h, p_) for h, p_ in zip(hyps, probs) if h]
        if not pairs:
            return {"word": None, "score": 0.0, "verified": 0, "trace": []}
        hyp_ph = {h: rr.text_phonemes(h) for h, _ in pairs}

        best_word: str | None = None
        best_score = -1.0

        def consider(word: str, score: float) -> None:
            nonlocal best_word, best_score
            if score > best_score or (score == best_score and word < best_word):
                best_word, best_score = word, score

        # Stage 1: the 185 graph nodes, always scored exactly (with boosts).
        # The excluded word competes later as a bare lexicon node instead.
        for w in rr.VOCAB:
            if w == exclude or w not in self.lex:
                continue
            consider(
                w, self._pair_score(w, rr.VOCAB_PH[w], pairs, hyp_ph, exclude, gamma, True)
            )

        # Stage 2: filter-and-verify over the open lexicon (boost 0 there).
        lbmin: np.ndarray | None = None
        for h, _ in pairs:
            lb = self.lower_bounds(hyp_ph[h])
            lbmin = lb if lbmin is None else np.minimum(lbmin, lb)
        order = np.argsort(lbmin, kind="stable")
        verified = 0
        for idx in order:
            if best_word is not None and best_score > 1.0 - lbmin[idx]:
                break
            w = self.words[idx]
            if w in self.vocab_set and w != exclude:
                continue  # already scored with its graph boosts in stage 1
            consider(
                w, self._pair_score(w, self.prons[idx], pairs, hyp_ph, exclude, gamma, False)
            )
            verified += 1

        trace = [
            {
                "beam": h,
                "p": round(p_, 3),
                "sim_to_pick": round(
                    max(
                        0.0,
                        1.0
                        - pd.phoneme_distance(
                            list(hyp_ph[h]),
                            rr.VOCAB_PH[best_word]
                            if best_word in self.vocab_set
                            else self.lex[best_word][0],
                        ),
                    ),
                    3,
                ),
            }
            for h, p_ in pairs
        ]
        return {
            "word": best_word,
            "score": round(best_score, 4),
            "verified": verified,
            "trace": trace,
        }

    def project_brute_force(
        self,
        beams: list[dict],
        exclude: str | None = None,
        gamma: float = GAMMA,
        universe: list[str] | None = None,
    ) -> dict:
        """Reference implementation without the index, for the equality test."""
        hyps, probs = beam_probs(beams)
        pairs = [(h, p_) for h, p_ in zip(hyps, probs) if h]
        if not pairs:
            return {"word": None, "score": 0.0}
        hyp_ph = {h: rr.text_phonemes(h) for h, _ in pairs}
        best_word, best_score = None, -1.0
        for w in universe if universe is not None else self.words:
            if w in self.vocab_set and w != exclude:
                ph, with_boost = rr.VOCAB_PH[w], True
            else:
                ph, with_boost = self.lex[w][0], False
            s = self._pair_score(w, ph, pairs, hyp_ph, exclude, gamma, with_boost)
            if s > best_score or (s == best_score and w < best_word):
                best_word, best_score = w, s
        return {"word": best_word, "score": round(best_score, 4)}
