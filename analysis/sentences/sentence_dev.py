"""Phase 10 development check of the sentence decoders (IMPROVEMENT_PLAN.md, design committed in b5ce6b8).

1. Builds 200 development sentences by joining development recordings (no training or test recordings):
   67 of two words, 67 of three, 50 of four, 16 of five; distinct words within a sentence; seed 20261020.
   The gap between two words is drawn uniformly from 0.1 to 0.4 s and filled with the recordings' own
   background sound. The words' edges are found with the D2 pause threshold (20 dB below the clip's peak,
   chosen from the training clips before any decoding; see sentence_decoder.TOP_DB).
2. Sends each sentence through the live server's preparation (pdsr.data.prepare.process_audio, then peak
   normalisation to -1 dBFS) and decodes it with free decoding, D1 (one search serves every bonus value)
   and D2, timing each.
3. Applies the pre-declared rules: D1's bonus is the grid value with the lowest WER (tie: smaller); then
   the design with the lower WER (tie: D1).

Outputs:
  analysis/sentences/dev_sentences.json                  how each sentence was built (committed)
  runs/sentences_dev/audio/D###.wav                      the joined audio (not committed)
  runs/sentences_dev/results.jsonl                       per sentence outputs (not committed)
  reports/sentences/sentence_decoder_dev_results.json    the summary the report and the freeze read

Usage: python analysis/sentences/sentence_dev.py [build|decode|summarise|all]
"""

import contextlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "analysis" / "contribution1", ROOT / "analysis" / "sentences"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import reranker as rr
import sentence_decoder as sd

from pdsr.metrics.wer_cer import normalize_text, wer

SEED = 20261020
LENGTHS = [2] * 67 + [3] * 67 + [4] * 50 + [5] * 16
GAP_S = (0.1, 0.4)
RUN = "whisper_medium_lora_1337"
DEV = ROOT / "data" / "processed" / "dev"
OUT = ROOT / "runs" / "sentences_dev"
AUDIO = OUT / "audio"
BUILD =ROOT / "analysis" / "sentences" / "dev_sentences.json"
SUMMARY = ROOT / "reports" / "sentences" / "sentence_decoder_dev_results.json"
SR = sd.SR


def activity(y: np.ndarray) -> tuple[int, int]:
    """First and last sample of the word in a clip, by the D2 pause threshold (pause_threshold.json)."""
    import librosa

    iv = librosa.effects.split(y, top_db=sd.TOP_DB, frame_length=sd.FRAME, hop_length=sd.HOP)
    return int(iv[0][0]), int(iv[-1][1])


def join(clips: list[np.ndarray], gaps: list[float]) -> tuple[np.ndarray, list[float]]:
    """Join word clips; each gap is filled with the clips' own background sound. Returns the audio and the real gaps."""
    k = len(clips)
    bounds = [activity(c) for c in clips]
    # padding kept on each side of each clip: full at the two ends, shared at each junction
    left = [bounds[0][0]] + [0] * (k - 1)
    right = [0] * (k - 1) + [len(clips[-1]) - bounds[-1][1]]
    actual = []
    for j, g in enumerate(gaps):
        want = round(g * SR)
        trail = len(clips[j]) - bounds[j][1]
        lead = bounds[j + 1][0]
        right[j] = min(trail, want // 2)
        left[j + 1] = min(lead, want - right[j])
        right[j] = min(trail, want - left[j + 1])
        actual.append(round((right[j] + left[j + 1]) / SR, 3))
    parts = [
        c[a - left[j] : b + right[j]]
        for j, (c, (a, b)) in enumerate(zip(clips, bounds, strict=True))
    ]
    return np.concatenate(parts), actual


def build() -> list[dict]:
    rows = [
        json.loads(line)
        for line in (DEV / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    recs: dict[str, list[str]] = {}
    for r in rows:
        recs.setdefault(r["text"], []).append(r["audio_path"])
    words = sorted(recs)
    rng = random.Random(SEED)
    clips = {}
    for r in rows:
        y, sr = sf.read(DEV / r["audio_path"], dtype="float32")
        assert sr == SR and y.ndim == 1
        clips[r["audio_path"]] = y
    AUDIO.mkdir(parents=True, exist_ok=True)
    built = []
    for i, k in enumerate(LENGTHS, start=1):
        chosen = rng.sample(words, k)
        paths = [rng.choice(recs[w]) for w in chosen]
        gaps = [rng.uniform(*GAP_S) for _ in range(k - 1)]
        y, actual = join([clips[p] for p in paths], gaps)
        sid = f"D{i:03d}"
        sf.write(AUDIO / f"{sid}.wav", y, SR, subtype="PCM_16")  # the phone sends 16-bit WAV
        built.append(
            {
                "id": sid,
                "text": " ".join(chosen),
                "words": k,
                "recordings": paths,
                "gaps_s": actual,
                "duration_s": round(len(y) / SR, 3),
            }
        )
    BUILD.write_text(
        json.dumps(
            {
                "seed": SEED,
                "gap_s": GAP_S,
                "source": "data/processed/dev (80 recordings)",
                "sentences": built,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    short = sum(g < GAP_S[0] for b in built for g in b["gaps_s"])
    print(
        f"built {len(built)} sentences; {short} junctions shorter than {GAP_S[0]} s for lack of padding"
    )
    return built


def load_model():
    import torch

    from nutq_server.server import Recogniser  # noqa: F401  (same loading code path, below)
    from pdsr.evaluate import _load_model_for_eval, _load_run_config
    from pdsr.utils.seeding import set_all_seeds

    run_dir = ROOT / "runs" / RUN
    cfg, _ = _load_run_config(run_dir)
    set_all_seeds(cfg.seed)
    model, processor, family = _load_model_for_eval(cfg, run_dir)
    assert family == "whisper"
    model = model.to("cuda").eval().half()
    assert torch.cuda.is_available()
    return model, processor


def live_input(path: Path) -> np.ndarray:
    """What the Nutq server decodes for an uploaded WAV: the corpus preparation, then -1 dBFS peak."""
    from nutq_server.server import peak_normalise
    from pdsr.data.prepare import process_audio

    return peak_normalise(process_audio(path).samples)


def decode() -> None:
    import torch

    print(f"power throttling off: {sd.prefer_speed()}", flush=True)
    built = json.loads(BUILD.read_text(encoding="utf-8"))["sentences"]
    model, processor = load_model()
    words = list(rr.VOCAB)
    out = OUT / "results.jsonl"
    # Resume: keep complete lines of an interrupted run (decoding is deterministic per sentence).
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            # a line cut off by the interruption is skipped
            with contextlib.suppress(json.JSONDecodeError, KeyError):
                done[json.loads(line)["id"]] = line
    out.write_text(
        "".join(done[b["id"]] + "\n" for b in built if b["id"] in done), encoding="utf-8"
    )
    if done:
        print(f"resuming after {len(done)} decoded sentences", flush=True)
    with out.open("a", encoding="utf-8") as f:
        for n, b in enumerate(built, start=1):
            if b["id"] in done:
                continue
            # The caching allocator otherwise grows until Windows spills GPU memory into shared
            # system memory, which slowed the first run about tenfold.
            torch.cuda.empty_cache()
            y = live_input(AUDIO / f"{b['id']}.wav")
            feats = sd.features(processor, y)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            free = sd.free_text(model, processor, feats)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            _, finished = sd.d1_decode(model, processor, feats, words, bonus=0.0)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            d2 = sd.d2_decode(model, processor, y, words)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            top = sorted(finished, key=lambda h: -h[1])[:10]
            row = {
                "id": b["id"],
                "ref": b["text"],
                "words": b["words"],
                "free": free,
                "d1": {
                    str(lam): " ".join(sd.best_sentence(finished, lam)) for lam in sd.BONUS_GRID
                },
                "d1_top10": [[" ".join(w), round(s, 4)] for w, s in top],
                "d2": " ".join(d2),
                "d2_parts": len(d2),
                "seconds": {
                    "free": round(t1 - t0, 3),
                    "d1": round(t2 - t1, 3),
                    "d2": round(t3 - t2, 3),
                },
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 10 == 0 or n == 1:
                gb = torch.cuda.max_memory_reserved() / 2**30
                print(
                    f"{n}/{len(built)} {b['id']}: ref={b['text']!r} free={free!r} d2={' '.join(d2)!r} "
                    f"times {row['seconds']} peak reserved {gb:.1f} GB",
                    flush=True,
                )
                torch.cuda.reset_peak_memory_stats()


def exact(ref: str, hyp: str) -> bool:
    return normalize_text(ref) == normalize_text(hyp)


def stats(rows, key) -> dict:
    refs = [r["ref"] for r in rows]
    hyps = [key(r) for r in rows]
    out = {
        "wer": round(wer(refs, hyps), 2),
        "exact": sum(exact(a, b) for a, b in zip(refs, hyps, strict=True)),
        "n": len(rows),
        "by_length": {},
    }
    for k in sorted({r["words"] for r in rows}):
        sub = [r for r in rows if r["words"] == k]
        out["by_length"][str(k)] = {
            "n": len(sub),
            "wer": round(wer([r["ref"] for r in sub], [key(r) for r in sub]), 2),
            "exact": sum(exact(r["ref"], key(r)) for r in sub),
        }
    return out


def summarise() -> dict:
    rows = [
        json.loads(line)
        for line in (OUT / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == len(LENGTHS), f"{len(rows)} results, expected {len(LENGTHS)}"
    d1 = {str(lam): stats(rows, lambda r, lam=lam: r["d1"][str(lam)]) for lam in sd.BONUS_GRID}
    best_wer = min(v["wer"] for v in d1.values())
    bonus = next(lam for lam in sd.BONUS_GRID if d1[str(lam)]["wer"] == best_wer)  # tie: smaller
    d2 = stats(rows, lambda r: r["d2"])
    free = stats(rows, lambda r: r["free"])
    chosen = "D1" if d1[str(bonus)]["wer"] <= d2["wer"] else "D2"  # tie: D1

    def times(key):
        t = np.array([r["seconds"][key] for r in rows])
        return {
            "median": round(float(np.median(t)), 3),
            "p90": round(float(np.percentile(t, 90)), 3),
        }

    words_out = {
        k: [len(normalize_text(r["d1"][str(bonus)]).split()) for r in rows] for k in ("d1",)
    }
    summary = {
        "design_commit": "b5ce6b8",
        "run": RUN,
        "sentences": len(rows),
        "free": free,
        "d1_by_bonus": d1,
        "d1_bonus": bonus,
        "d1": d1[str(bonus)],
        "d2": d2,
        "chosen": chosen,
        "seconds": {"free": times("free"), "d1": times("d1"), "d2": times("d2")},
        "d1_words_output_vs_reference": {
            "same": sum(a == r["words"] for a, r in zip(words_out["d1"], rows, strict=True)),
            "fewer": sum(a < r["words"] for a, r in zip(words_out["d1"], rows, strict=True)),
            "more": sum(a > r["words"] for a, r in zip(words_out["d1"], rows, strict=True)),
        },
        "d2_parts_vs_reference": {
            "same": sum(r["d2_parts"] == r["words"] for r in rows),
            "fewer": sum(r["d2_parts"] < r["words"] for r in rows),
            "more": sum(r["d2_parts"] > r["words"] for r in rows),
        },
        "free_one_word_outputs": sum(len(normalize_text(r["free"]).split()) == 1 for r in rows),
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {k: summary[k] for k in ("free", "d1_bonus", "d1", "d2", "chosen", "seconds")}, indent=1
        )
    )
    return summary


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("build", "all"):
        build()
    if step in ("decode", "all"):
        decode()
    if step in ("summarise", "all"):
        summarise()
