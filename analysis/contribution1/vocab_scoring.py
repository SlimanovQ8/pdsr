"""Full-vocabulary scoring (IMPROVEMENT_PLAN.md, Phases 2 to 4).

For one recording the Whisper encoder runs once; then every vocabulary word is
scored by teacher forcing: the decoder log-probability of the exact label
sequence that word had in training.

Label sequence of a word w: ``processor.tokenizer(w).input_ids``, the same call
as ``attach_whisper_transform`` in pdsr/data/dataset.py:

    <|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|> w-tokens <|endoftext|>

The first four tokens are the forced prompt that generation also starts from.
Training saw this exact decoder input: the collator strips the leading
<|startoftranscript|> from the labels and the model's shift_tokens_right puts
it back. The score sums the log-probabilities of the tokens after the prompt,
that is the word's own tokens and <|endoftext|>. The prompt tokens are left
out: their log-probabilities are the same for every word of a recording, and
the beam scores saved by export_beams.py leave them out too.

Pre-declared variants (the plan allows no others):
  V1  sum of the scored token log-probabilities
  V2  V1 divided by the number of scored tokens (word tokens + <|endoftext|>),
      the length normalisation of the saved beam scores (length_penalty 1.0)

The sequences go through the decoder as one right-padded batch. Causal masking
means padding never reaches a real position, and log-probabilities are
gathered only on real tokens. log_softmax runs in fp32 on the model's raw
logits, the distribution training optimised (generation additionally
suppresses a few special tokens; that changes nothing for these sequences
beyond a negligible renormalisation).
"""

import numpy as np

VARIANTS = ("V1", "V2")


def label_ids(tokenizer, words) -> list[list[int]]:
    """Training label ids of each word (pdsr/data/dataset.py, same call)."""
    return tokenizer(list(words)).input_ids


def prompt_ids(tokenizer) -> list[int]:
    """The forced decoder prompt: <|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>."""
    return list(tokenizer.prefix_tokens)


def encode(model, input_features):
    """Encoder output for one recording; ``input_features`` has batch size 1."""
    import torch

    feats = input_features.to(device=model.device, dtype=model.dtype)
    with torch.no_grad():
        return model.get_encoder()(feats).last_hidden_state


def score_sequences(
    model, encoder_hidden, sequences: list[list[int]], n_prompt: int
) -> tuple[np.ndarray, np.ndarray]:
    """Teacher-forced log-probability of each full decoder sequence.

    Args:
        encoder_hidden: encoder output of one recording, shape (1, frames, d).
        sequences: full token sequences, each starting with the prompt.
        n_prompt: number of prompt tokens; only tokens after them are scored.

    Returns:
        (sum of token log-probabilities, number of scored tokens), one entry
        per sequence.
    """
    import torch
    from transformers.modeling_outputs import BaseModelOutput

    n = len(sequences)
    width = max(len(s) for s in sequences) - 1
    pad = model.config.pad_token_id
    inputs = torch.full((n, width), pad, dtype=torch.long)
    targets = torch.full((n, width), -100, dtype=torch.long)
    for i, seq in enumerate(sequences):
        if len(seq) <= n_prompt:
            raise ValueError(f"sequence {i} has nothing after the prompt")
        inputs[i, : len(seq) - 1] = torch.tensor(seq[:-1])
        targets[i, : len(seq) - 1] = torch.tensor(seq[1:])
    # Position t predicts token t + 1: positions before n_prompt - 1 predict
    # prompt tokens, which are not scored.
    targets[:, : n_prompt - 1] = -100

    device = encoder_hidden.device
    inputs, targets = inputs.to(device), targets.to(device)
    enc = BaseModelOutput(last_hidden_state=encoder_hidden.expand(n, -1, -1))
    with torch.no_grad():
        logits = model(encoder_outputs=enc, decoder_input_ids=inputs, use_cache=False).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        real = targets.ne(-100)
        tok = logp.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        sums = torch.where(real, tok, torch.zeros_like(tok)).sum(dim=-1)
    return sums.cpu().numpy().astype(np.float64), real.sum(dim=-1).cpu().numpy()


def score_vocab(model, processor, input_features, words) -> tuple[np.ndarray, np.ndarray]:
    """Score every word for one recording.

    Returns:
        (V1 scores, number of scored tokens per word), in the order of ``words``.
    """
    tokenizer = processor.tokenizer
    labels = label_ids(tokenizer, words)
    prompt = prompt_ids(tokenizer)
    for word, ids in zip(words, labels, strict=True):
        if ids[: len(prompt)] != prompt or ids[-1] != tokenizer.eos_token_id:
            raise ValueError(f"unexpected label sequence for {word!r}: {ids}")
    return score_sequences(model, encode(model, input_features), labels, len(prompt))


def variant_scores(sums: np.ndarray, counts: np.ndarray, variant: str) -> np.ndarray:
    """V1 or V2 scores from the saved sums and token counts."""
    if variant == "V1":
        return np.asarray(sums, dtype=np.float64)
    if variant == "V2":
        return np.asarray(sums, dtype=np.float64) / np.asarray(counts, dtype=np.float64)
    raise ValueError(f"unknown variant {variant!r}; pre-declared: {VARIANTS}")


def ranked(scores, words, exclude: str | None = None) -> list[tuple[str, float]]:
    """(word, score) best first; ``exclude`` drops one word (leave-word-out).

    Ties keep vocabulary order, so the result is deterministic.
    """
    pairs = [(w, float(s)) for w, s in zip(words, scores, strict=True) if w != exclude]
    if exclude is not None and len(pairs) == len(words):
        raise ValueError(f"{exclude!r} is not in the vocabulary")
    return sorted(pairs, key=lambda p: -p[1])


def predict(scores, words, exclude: str | None = None) -> str:
    """The best-scoring word, optionally with one word left out."""
    return ranked(scores, words, exclude)[0][0]


def margin(scores, words, exclude: str | None = None) -> float:
    """Best minus second-best score (the confidence signal)."""
    top = ranked(scores, words, exclude)
    return top[0][1] - top[1][1]


def greedy_logprob(model, processor, input_features, max_new_tokens: int = 64):
    """Greedy decoding from the same prompt, for the consistency check.

    Returns:
        (full token sequence, sum of log-probabilities of the generated tokens
        under the raw logits, number of generated tokens).
    """
    import torch

    feats = input_features.to(device=model.device, dtype=model.dtype)
    with torch.no_grad():
        out = model.generate(
            feats,
            num_beams=1,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_logits=True,
        )
    seq = out.sequences[0].tolist()
    generated = seq[len(seq) - len(out.logits) :]
    total = 0.0
    for step, token in zip(out.logits, generated, strict=True):
        total += float(torch.log_softmax(step[0].float(), dim=-1)[token])
    return seq, total, len(generated)
