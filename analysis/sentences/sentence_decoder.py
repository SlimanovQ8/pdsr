"""Sentence decoding over the 185-word vocabulary (IMPROVEMENT_PLAN.md, Phase 10).

Two designs, pre-declared in the plan (commit b5ce6b8) before any sentence audio was decoded:

D1  Constrained beam search. A hypothesis is a sequence of vocabulary words, scored as the decoder
    log-probability of ``processor.tokenizer(" ".join(words)).input_ids`` after the forced prompt: the
    multi-word form of the frozen V1 single-word score (analysis/contribution1/vocab_scoring.py). Every kept
    prefix is extended by each of the 185 words; the BEAM best prefixes (scored without <|endoftext|>) are
    kept, and every extension is also a finished hypothesis (scored with <|endoftext|>). The output maximises
    the finished score plus ``bonus`` times the number of words; ``bonus`` is the only tuned setting.
D2  Split at pauses, then recognise each part with the frozen V1 single-word scorer. The pause criterion is
    the corpus trimming one (pdsr/data/prepare.py). Nothing is tuned.

The free-decoding baseline is the adapted model's own beam search (width 5), as in the Nutq server.

Scoring many sequences against one recording would recompute the cross-attention keys and values of the
whole 30-second encoder output for every sequence. ``SentenceScorer`` computes them once per recording and
shares them across the batch as broadcast views, which gives the same numbers (see the unit tests) at a
fraction of the cost.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "analysis" / "contribution1"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import vocab_scoring as vs

SR = 16_000
BEAM = 4  # D1 beam width, fixed in the plan
MAX_WORDS = 6  # D1 longest hypothesis, fixed in the plan
BONUS_GRID = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)  # D1 word bonus candidates, pre-declared
# D2 pause criterion. The plan named the corpus trimming rule (40 dB below the peak), but that rule hears the
# background of most clips as sound (both edges of only 168 of 592 training clips), so it cannot find pauses.
# Before any sentence was decoded, the threshold was chosen from the training clips by a fixed rule
# (pause_threshold.py, pause_threshold.json): 20 dB. Frame, hop, merge, drop and pad rules are as declared.
TOP_DB = 20
FRAME, HOP = 512, 128
MIN_GAP_S = 0.15
MIN_PART_S = 0.15
PAD_S = 0.2
FREE_BEAMS = 5
FREE_MAX_TOKENS = 64


# ---------------------------------------------------------------- D1 scoring


class SentenceScorer:
    """Scores word sequences against one recording with the decoder, teacher forced.

    ``__call__(hypotheses)`` returns two arrays: the log-probability of each hypothesis's tokens after the
    prompt without <|endoftext|> (a prefix that may continue) and with it (a finished sentence).
    """

    def __init__(self, model, processor, input_features, words, chunk: int = 185):
        self.model = model
        self.chunk = chunk
        tok = processor.tokenizer
        self.prompt = vs.prompt_ids(tok)
        self.eos = tok.eos_token_id
        n = len(self.prompt)
        # Token pieces of each word: as the first word (no leading space, as the training labels) and as a
        # later word (with the space the tokenizer writes). ``ids`` joins them; the unit tests check that this
        # equals tokenizing the joined string.
        self.first = {w: tok(w).input_ids[n:-1] for w in words}
        self.later = {w: tok(" " + w).input_ids[n:-1] for w in words}
        self.encoder_hidden = vs.encode(model, input_features)
        self.kv = cross_attention_kv(model, self.encoder_hidden)

    def ids(self, words) -> list[int]:
        out = list(self.prompt) + list(self.first[words[0]])
        for w in words[1:]:
            out += self.later[w]
        return [*out, self.eos]

    def __call__(self, hypotheses) -> tuple[np.ndarray, np.ndarray]:
        prefix, full = [], []
        for i in range(0, len(hypotheses), self.chunk):
            p, f = self._score([self.ids(h) for h in hypotheses[i : i + self.chunk]])
            prefix.append(p)
            full.append(f)
        return np.concatenate(prefix), np.concatenate(full)

    def _score(self, sequences) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from transformers.modeling_outputs import BaseModelOutput

        model, n_prompt = self.model, len(self.prompt)
        n = len(sequences)
        width = max(len(s) for s in sequences) - 1
        inputs = torch.full((n, width), model.config.pad_token_id, dtype=torch.long)
        targets = torch.full((n, width), -100, dtype=torch.long)
        last = torch.zeros(n, dtype=torch.long)
        for i, seq in enumerate(sequences):
            inputs[i, : len(seq) - 1] = torch.tensor(seq[:-1])
            targets[i, : len(seq) - 1] = torch.tensor(seq[1:])
            last[i] = len(seq) - 2  # position that predicts <|endoftext|>
        targets[:, : n_prompt - 1] = -100
        device = self.encoder_hidden.device
        inputs, targets, last = inputs.to(device), targets.to(device), last.to(device)
        enc = BaseModelOutput(last_hidden_state=self.encoder_hidden.expand(n, -1, -1))
        with torch.no_grad():
            logits = model(
                encoder_outputs=enc,
                decoder_input_ids=inputs,
                past_key_values=shared_cross_cache(self.kv, n),
                use_cache=True,
            ).logits
            logp = torch.log_softmax(logits.float(), dim=-1)
            real = targets.ne(-100)
            tok = logp.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            full = torch.where(real, tok, torch.zeros_like(tok)).sum(dim=-1)
            eos = tok.gather(-1, last.unsqueeze(-1)).squeeze(-1)
        full = full.cpu().numpy().astype(np.float64)
        return full - eos.cpu().numpy().astype(np.float64), full


def cross_attention_kv(model, encoder_hidden):
    """Each decoder layer's cross-attention keys and values for one recording (batch 1)."""
    import torch

    out = []
    with torch.no_grad():
        for layer in model.get_decoder().layers:
            attn = layer.encoder_attn
            shape = (1, -1, attn.num_heads, attn.head_dim)
            k = attn.k_proj(encoder_hidden).view(shape).transpose(1, 2).contiguous()
            v = attn.v_proj(encoder_hidden).view(shape).transpose(1, 2).contiguous()
            out.append((k, v))
    return out


def shared_cross_cache(kv, n: int):
    """A decoder cache whose cross-attention entries are batch-1 tensors broadcast to ``n`` rows.

    The cache marks every layer's cross-attention as already computed, so the decoder reuses these keys and
    values instead of projecting the encoder output again for each of the ``n`` sequences.
    """
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    cross = DynamicCache()
    for i, (k, v) in enumerate(kv):
        cross.update(k, v, i)
    for layer in cross.layers:
        layer.keys = layer.keys.expand(n, -1, -1, -1)
        layer.values = layer.values.expand(n, -1, -1, -1)
    cache = EncoderDecoderCache(DynamicCache(), cross)
    assert all(cache.is_updated.values()) and len(cache.is_updated) == len(kv)
    return cache


# ---------------------------------------------------------------- D1 search


def beam_search(score, words, beam: int = BEAM, max_words: int = MAX_WORDS):
    """Every finished hypothesis the search visits, as (word tuple, finished score).

    ``score(hypotheses)`` returns (prefix scores, finished scores) for a list of word tuples. The bonus is
    not applied here: it changes only the choice between finished hypotheses of different lengths (all
    prefixes compared within a step have the same length), so one search serves every bonus value.
    """
    finished = []
    prefixes = [()]
    for _ in range(max_words):
        candidates = [(*p, w) for p in prefixes for w in words]
        prefix_scores, finished_scores = score(candidates)
        finished += list(zip(candidates, (float(s) for s in finished_scores), strict=True))
        order = np.argsort(-np.asarray(prefix_scores), kind="stable")[:beam]
        prefixes = [candidates[i] for i in order]
    return finished


def best_sentence(finished, bonus: float) -> tuple[str, ...]:
    """The finished hypothesis with the highest score plus ``bonus`` per word (first one on a tie)."""
    best, best_value = None, -np.inf
    for words, s in finished:
        value = s + bonus * len(words)
        if value > best_value:
            best, best_value = words, value
    return best


def d1_decode(model, processor, input_features, words, bonus: float):
    """D1 output words for one recording, plus the full list of finished hypotheses."""
    scorer = SentenceScorer(model, processor, input_features, words)
    finished = beam_search(scorer, list(words))
    return best_sentence(finished, bonus), finished


# ---------------------------------------------------------------- D2


def split_at_pauses(y: np.ndarray, sr: int = SR) -> list[np.ndarray]:
    """Parts of a take separated by pauses (the plan's D2 rule; nothing tuned).

    Non-silent intervals are found with the corpus trimming criterion; intervals less than MIN_GAP_S apart
    are merged; parts shorter than MIN_PART_S are dropped; each part keeps up to PAD_S of the take's own
    audio on each side, never more than half the gap to its neighbour.
    """
    import librosa

    if y.size == 0 or float(np.max(np.abs(y))) < 1e-4:
        return []
    intervals = librosa.effects.split(y, top_db=TOP_DB, frame_length=FRAME, hop_length=HOP)
    merged = []
    for a, b in intervals:
        if merged and a - merged[-1][1] < MIN_GAP_S * sr:
            merged[-1][1] = int(b)
        else:
            merged.append([int(a), int(b)])
    parts = [(a, b) for a, b in merged if b - a >= MIN_PART_S * sr]
    pad = int(PAD_S * sr)
    out = []
    for i, (a, b) in enumerate(parts):
        left_room = a - parts[i - 1][1] if i > 0 else a
        right_room = parts[i + 1][0] - b if i + 1 < len(parts) else len(y) - b
        lo = a - min(pad, left_room // 2 if i > 0 else left_room)
        hi = b + min(pad, right_room // 2 if i + 1 < len(parts) else right_room)
        out.append(y[lo:hi])
    return out


def d2_decode(model, processor, y: np.ndarray, words) -> tuple[str, ...]:
    """D2 output words: one frozen-V1 word per part."""
    out = []
    for part in split_at_pauses(y):
        feats = processor.feature_extractor(
            [part], sampling_rate=SR, return_tensors="pt"
        ).input_features
        sums, _ = vs.score_vocab(model, processor, feats, list(words))
        out.append(vs.predict(vs.variant_scores(sums, None, "V1"), list(words)))
    return tuple(out)


# ---------------------------------------------------------------- free decoding


def free_text(model, processor, input_features) -> str:
    """The adapted model's own text: beam search of width 5, as the Nutq server."""
    import torch

    feats = input_features.to(device=model.device, dtype=model.dtype)
    with torch.no_grad():
        out = model.generate(
            feats, num_beams=FREE_BEAMS, do_sample=False, max_new_tokens=FREE_MAX_TOKENS
        )
    return processor.batch_decode(out, skip_special_tokens=True)[0].strip()


def features(processor, y: np.ndarray):
    return processor.feature_extractor([y], sampling_rate=SR, return_tensors="pt").input_features
