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

Scoring many sequences against one recording with the library decoder would project, and then copy, the
cross-attention keys and values of the whole 30-second encoder output once per sequence. ``SentenceScorer``
computes them once per recording, and ``decoder_hidden`` lets every sequence of a batch attend to them in a
single call. The numbers equal the library path up to rounding (see the unit tests); the cost is a small
fraction.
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
# Sequences per decoder batch: one D1 search step (4 prefixes x 185 words) in one batch. The decoder pass below
# folds the batch into one query row for cross-attention, and the output layer runs in blocks of ROWS scored
# positions, so this needs little memory. (Running the library decoder on a batch let attention copy the
# 30-second keys and values once per sequence: about 9 GB of traffic per batch, and over the 8 GB card Windows
# pages GPU memory to system memory.) Fewer, larger batches also mean fewer GPU launches, which dominate
# the time on a busy CPU.
CHUNK = BEAM * 185
ROWS = 2048


def prefer_speed() -> bool:
    """On Windows, opt this process out of power throttling and raise it to above-normal priority.

    Windows slows processes it treats as background (started from a hidden console, as the analysis runs
    and the Nutq server can be): every GPU launch then waits on a throttled CPU thread. Measured on this
    PC: about 1.7 times faster with the opt-out. Elsewhere it does nothing. Returns True when it applied.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    k32.SetProcessInformation.restype = wintypes.BOOL
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    # ProcessPowerThrottling (4): execution speed (0x1) and timer resolution (0x4) throttling off
    state = PowerThrottlingState(1, 0x1 | 0x4, 0)
    me = k32.GetCurrentProcess()
    throttling_off = k32.SetProcessInformation(me, 4, ctypes.byref(state), ctypes.sizeof(state))
    above_normal = k32.SetPriorityClass(me, 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS
    return bool(throttling_off and above_normal)


# ---------------------------------------------------------------- D1 scoring


class SentenceScorer:
    """Scores word sequences against one recording with the decoder, teacher forced.

    ``__call__(hypotheses)`` returns two arrays: the log-probability of each hypothesis's tokens after the
    prompt without <|endoftext|> (a prefix that may continue) and with it (a finished sentence).
    """

    def __init__(self, model, processor, input_features, words, chunk: int = CHUNK):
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
        with torch.no_grad():
            hidden = decoder_hidden(model, inputs, self.kv)
            real = targets.ne(-100)
            # the output layer and log_softmax only where a token is scored, in blocks of rows
            rows, want = hidden[real], targets[real]
            picked = []
            for i in range(0, rows.shape[0], ROWS):
                logits = model.get_output_embeddings()(rows[i : i + ROWS])
                logp = torch.log_softmax(logits.float(), dim=-1)
                picked.append(logp.gather(-1, want[i : i + ROWS].unsqueeze(-1)).squeeze(-1))
            tok = torch.zeros(targets.shape, dtype=torch.float32, device=device)
            tok[real] = torch.cat(picked)
            full = tok.sum(dim=-1)
            eos = tok.gather(-1, last.unsqueeze(-1)).squeeze(-1)
        full = full.cpu().numpy().astype(np.float64)
        return full - eos.cpu().numpy().astype(np.float64), full


def decoder_hidden(model, input_ids, kv):
    """The Whisper decoder's last hidden states for a right-padded batch, all against one recording.

    Layer for layer the same computation as the library's WhisperDecoderLayer (pre-norm self-attention,
    cross-attention, feed-forward; query pre-scaled, attention scale 1; final layer norm), with one change:
    cross-attention has no mask and every sequence attends to the same keys and values, so the batch is
    folded into a single query row and attends once, instead of once per sequence. The unit tests check that
    the scores equal the library path. Right padding needs no mask beyond the causal one: a real position
    never attends to a later one.
    """
    import torch.nn.functional as F

    dec = model.get_decoder()
    n, width = input_ids.shape
    h = dec.embed_tokens(input_ids) + dec.embed_positions.weight[:width].to(
        dec.embed_tokens.weight.dtype
    )
    for layer, (k_cross, v_cross) in zip(dec.layers, kv, strict=True):
        sa, ca = layer.self_attn, layer.encoder_attn
        heads, hd = sa.num_heads, sa.head_dim

        def split(x, heads=heads, hd=hd):
            return x.view(n, width, heads, hd).transpose(1, 2)

        residual = h
        x = layer.self_attn_layer_norm(h)
        q = split(sa.q_proj(x) * sa.scaling)
        att = F.scaled_dot_product_attention(
            q, split(sa.k_proj(x)), split(sa.v_proj(x)), is_causal=True, scale=1.0
        )
        h = residual + sa.out_proj(att.transpose(1, 2).reshape(n, width, heads * hd))

        residual = h
        x = layer.encoder_attn_layer_norm(h)
        q = (ca.q_proj(x) * ca.scaling).view(n * width, heads, hd).transpose(0, 1).unsqueeze(0)
        att = F.scaled_dot_product_attention(
            q, k_cross, v_cross, scale=1.0
        )  # (1, heads, n*width, hd)
        att = att.squeeze(0).transpose(0, 1).reshape(n, width, heads * hd)
        h = residual + ca.out_proj(att)

        residual = h
        x = layer.final_layer_norm(h)
        h = residual + layer.fc2(layer.activation_fn(layer.fc1(x)))
    return dec.layer_norm(h)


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
    words = list(words)
    out = []
    for part in split_at_pauses(y):
        # The frozen V1 score of every word: a one-word hypothesis's finished score is exactly the V1
        # label score (unit test), computed with the shared cross-attention cache to save memory.
        scorer = SentenceScorer(model, processor, features(processor, part), words)
        _, v1 = scorer([(w,) for w in words])
        out.append(vs.predict(v1, words))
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
