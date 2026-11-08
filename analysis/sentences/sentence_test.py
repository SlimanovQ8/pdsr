"""Phase 16 of EXTENSION_PLAN.md: the single test pass of the four sentence models (test-set log P20 to P23).

The settings are frozen in analysis/sentences/sentence_test_config.json, which is committed together with this script
before any test recording is decoded. Each run is scored once: `score` refuses to run when the run's test outputs
already exist. One Whisper job at a time on the GPU.

Commands (from the repository root):
  phrase-dev     development only: score the 60 phrases for the 28 real development sentences with random seed 1337,
                 write reports/sentences/closed_phrase_dev.json and print the variant the pre-declared rule picks
                 (more sentences fully right; a tie keeps V1, the frozen variant of full-vocabulary scoring)
  score <run>    the test pass of one run: D1 (primary), free decoding and D2 (secondary) on the 20 test sentences,
                 closed-phrase scoring over the 60 phrases, then pdsr eval on the 68 test words
  evaluate       the pre-declared outputs: reports/sentences/sentence_test_results.json
"""

import json
import random
import subprocess
import sys
import time
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "analysis" / "contribution1", ROOT / "analysis" / "sentences"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pdsr.metrics.wer_cer import normalize_text, wer
from pdsr.utils.io import read_jsonl

CONFIG_PATH = ROOT / "analysis" / "sentences" / "sentence_test_config.json"
DATA = ROOT / "data" / "processed_sentence_model"
TEST_DIR = (ROOT / "data" / "processed_sentences" / "test").resolve()
DEV_SENTENCES = DATA / "dev_sentences"
TEST_SENTENCES = DATA / "test_sentences"
REPORTS = ROOT / "reports" / "sentences"
RUNS = ROOT / "runs"
PHRASES_PATH = ROOT / "analysis" / "sentences" / "recording_sentences.json"
DEV_RUN = "whisper_medium_lora_sentences_random_1337"
METHODS = ("d1", "free", "d2", "phrase")


def phrases() -> list[str]:
    return [s["text"] for s in json.loads(PHRASES_PATH.read_text(encoding="utf-8"))["sentences"]]


def config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def outputs_path(run: str) -> Path:
    return RUNS / "sentences_test" / run / "test_sentences.jsonl"


def test_path(path: Path) -> Path:
    """Resolve a sentence test recording and refuse anything outside the sentence test partition."""
    p = path.resolve()
    if not p.is_relative_to(TEST_DIR):
        raise SystemExit(f"refusing non-test audio: {p}")
    return p


def pick_phrase(sums: np.ndarray, counts: np.ndarray, texts: list[str], variant: str) -> str:
    """The best phrase under V1 (sum of token log-probabilities) or V2 (V1 per scored token); ties keep list order."""
    scores = sums if variant == "V1" else sums / counts
    return texts[int(np.argmax(scores))]


def choose_variant(right: dict[str, int]) -> str:
    """Pre-declared rule: more development sentences fully right; a tie keeps V1."""
    return "V2" if right["V2"] > right["V1"] else "V1"


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_wer(refs: list[str], hyps: list[str], resamples: int, seed: int) -> tuple[float, float]:
    """95% percentile interval of the pooled WER, resampling recordings with replacement."""
    rng = random.Random(seed)
    n = len(refs)
    words = [len(normalize_text(r).split()) for r in refs]
    errors = [wer([r], [h]) * w / 100 for r, h, w in zip(refs, hyps, words, strict=True)]
    values = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        values.append(100 * sum(errors[i] for i in idx) / sum(words[i] for i in idx))
    values.sort()
    return round(values[int(0.025 * resamples)], 2), round(values[int(0.975 * resamples) - 1], 2)


def load(run: str):
    import sentence_dev as dev

    dev.RUN = run
    return dev.load_model()


def phrase_scores(model, processor, feats, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    import vocab_scoring as vs

    return vs.score_vocab(model, processor, feats, texts)


def cmd_phrase_dev() -> None:
    import sentence_decoder as sd
    import sentence_dev as dev

    texts = phrases()
    model, processor = load(DEV_RUN)
    rows = []
    for m in read_jsonl(DEV_SENTENCES / "manifest.jsonl"):
        y = dev.live_input(DEV_SENTENCES / m["audio_path"])
        sums, counts = phrase_scores(model, processor, sd.features(processor, y), texts)
        rows.append({"audio": Path(m["audio_path"]).stem, "ref": m["text"],
                     **{v: pick_phrase(sums, counts, texts, v) for v in ("V1", "V2")}})
    right = {v: sum(normalize_text(r[v]) == normalize_text(r["ref"]) for r in rows) for v in ("V1", "V2")}
    refs = [r["ref"] for r in rows]
    out = {"run": DEV_RUN, "split": "dev_sentences", "n": len(rows), "fully_right": right,
           "wer": {v: round(wer(refs, [r[v] for r in rows]), 2) for v in ("V1", "V2")},
           "variant": choose_variant(right), "rows": rows}
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "closed_phrase_dev.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def cmd_score(run: str) -> None:
    import sentence_decoder as sd
    import sentence_dev as dev
    import torch
    from sentence_model_dev import summary_path

    cfg = config()
    if run not in cfg["runs"]:
        raise SystemExit(f"{run} is not one of the frozen runs")
    variant = cfg["sentences"]["closed_phrase"]["variant"]
    out = outputs_path(run)
    words_metrics = RUNS / run / "metrics_test_words.json"
    if out.exists() or words_metrics.exists():
        raise SystemExit(f"{run}: test outputs exist; the test pass runs once per run")
    bonus = float(json.loads(summary_path(run).read_text(encoding="utf-8"))["d1_bonus"])
    import reranker as rr

    texts = phrases()
    vocab = list(rr.VOCAB)  # the same list, in the same order, as the development checks
    assert len(vocab) == 185, len(vocab)
    started = datetime.now()
    print(f"{run}: test pass started {started:%Y-%m-%d %H:%M:%S}, D1 bonus {bonus}, phrase variant {variant}", flush=True)
    model, processor = load(run)
    rows = []
    for m in read_jsonl(TEST_SENTENCES / "manifest.jsonl"):
        path = test_path(TEST_SENTENCES / m["audio_path"])
        y = dev.live_input(path)
        feats = sd.features(processor, y)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, finished = sd.d1_decode(model, processor, feats, vocab, bonus=bonus)
        d1 = " ".join(sd.best_sentence(finished, bonus))
        free = sd.free_text(model, processor, feats)
        d2 = " ".join(sd.d2_decode(model, processor, y, vocab))
        sums, counts = phrase_scores(model, processor, feats, texts)
        torch.cuda.synchronize()
        rows.append({"audio": path.stem, "ref": m["text"], "words": len(m["text"].split()), "d1": d1, "free": free,
                     "d2": d2, "phrase": pick_phrase(sums, counts, texts, variant),
                     "seconds": round(time.perf_counter() - t0, 3)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    print(f"{run}: {len(rows)} test sentences decoded; now the 68 test words", flush=True)
    subprocess.run([sys.executable, "-m", "pdsr", "eval", "--run", f"runs/{run}", "--split", "test_words"], cwd=ROOT,
                   check=True)
    meta = {"run": run, "started": f"{started:%Y-%m-%d %H:%M:%S}", "finished": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            "d1_bonus": bonus, "phrase_variant": variant, "n_sentences": len(rows),
            "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                  text=True).stdout.strip()}
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"=== TEST PASS COMPLETE {meta['finished']}: {run} ===", flush=True)


def summarise(refs: list[str], hyps: list[str], lengths: list[int], boot: dict) -> dict:
    words = sum(len(normalize_text(r).split()) for r in refs)
    by_len = {}
    for n in sorted(set(lengths)):
        idx = [i for i, k in enumerate(lengths) if k == n]
        by_len[str(n)] = {"n": len(idx), "wer": round(wer([refs[i] for i in idx], [hyps[i] for i in idx]), 2),
                          "fully_right": sum(normalize_text(refs[i]) == normalize_text(hyps[i]) for i in idx)}
    return {"wer": round(wer(refs, hyps), 2), "word_errors": round(wer(refs, hyps) * words / 100), "words": words,
            "fully_right": sum(normalize_text(a) == normalize_text(b) for a, b in zip(refs, hyps, strict=True)),
            "n": len(refs), "ci95": bootstrap_wer(refs, hyps, boot["resamples"], boot["seed"]), "by_length": by_len}


def cmd_evaluate() -> None:
    cfg = config()
    boot = cfg["bootstrap"]
    results = {"config": str(CONFIG_PATH.relative_to(ROOT)), "runs": {}}
    for run in cfg["runs"]:
        rows = read_jsonl(outputs_path(run))
        refs, lengths = [r["ref"] for r in rows], [r["words"] for r in rows]
        sent = {m: summarise(refs, [r[m] for r in rows], lengths, boot) for m in METHODS}
        words = {Path(r["audio"]).stem: r for r in read_jsonl(RUNS / run / "predictions_test_words.jsonl")}
        seed = run.rsplit("_", 1)[1]
        base = {Path(r["audio"]).stem: r for r in read_jsonl(RUNS / f"whisper_medium_lora_aug_{seed}" / "predictions.jsonl")}
        assert set(words) == set(base), "the 68 test words differ from the baseline's"
        right = {a: normalize_text(r["ref"]) == normalize_text(r["hyp"]) for a, r in words.items()}
        right_base = {a: normalize_text(r["ref"]) == normalize_text(r["hyp"]) for a, r in base.items()}
        fixed = sum(right[a] and not right_base[a] for a in words)
        broken = sum(right_base[a] and not right[a] for a in words)
        wrefs = [words[a]["ref"] for a in sorted(words)]
        results["runs"][run] = {
            "sentences": sent,
            "words": {"n": len(words), "wer": round(wer(wrefs, [words[a]["hyp"] for a in sorted(words)]), 2),
                      "exact": sum(right.values()), "baseline": f"whisper_medium_lora_aug_{seed}",
                      "baseline_exact": sum(right_base.values()),
                      "baseline_wer": round(wer(wrefs, [base[a]["hyp"] for a in sorted(words)]), 2),
                      "fixed": fixed, "broken": broken, "mcnemar_p": round(mcnemar(fixed, broken), 4)},
            "meta": json.loads((outputs_path(run).parent / "meta.json").read_text(encoding="utf-8")),
        }
    chosen = [r for r in cfg["runs"] if "_random_" in r]
    results["random_mean"] = {
        m: {"wer": round(float(np.mean([results["runs"][r]["sentences"][m]["wer"] for r in chosen])), 2),
            "fully_right": round(float(np.mean([results["runs"][r]["sentences"][m]["fully_right"] for r in chosen])), 2)}
        for m in METHODS}
    results["random_mean"]["words_wer"] = round(float(np.mean([results["runs"][r]["words"]["wer"] for r in chosen])), 2)
    out = REPORTS / "sentence_test_results.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps({r: {"d1": v["sentences"]["d1"]["wer"], "phrase_right": v["sentences"]["phrase"]["fully_right"],
                          "words": v["words"]["wer"]} for r, v in results["runs"].items()}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "phrase-dev":
        cmd_phrase_dev()
    elif sys.argv[1] == "score" and len(sys.argv) == 3:
        cmd_score(sys.argv[2])
    elif sys.argv[1] == "evaluate":
        cmd_evaluate()
    else:
        raise SystemExit(__doc__)
