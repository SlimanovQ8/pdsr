"""Full-vocabulary scoring, Phase 4: the single frozen test pass (IMPROVEMENT_PLAN.md, P15).

Runs only at the configuration frozen in analysis/contribution1/vocab_scoring_config.json
(variant V1), committed together with this script before any test recording was
scored. Each system is scored once: `score` refuses to run when the run's
vocab_scores_test.jsonl already exists.

Commands (from the repo root, one Whisper job at a time on the GPU):
  score <run>   score all 185 words for the 68 test recordings with the run's model
                and save runs/<run>/vocab_scores_test.jsonl
  evaluate      compute the pre-declared outputs of the config and write
                reports/contribution1/vocab_scoring_test_results.json

Baselines, as frozen: beam 1 of runs/<run>/beams_test.jsonl for LoRA seed 1337 and
unadapted Whisper (plus the re-ranker at gamma 1.0 and the Chapter 8 gate on the same
lists); the reported test outputs (predictions.jsonl) for LoRA seeds 2024 and 42.
"""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "followup"))

import reranker as rr
import vocab_scoring as vs
import vocab_scoring_dev as dev

SPLIT = "test"
TEST_DIR = (ROOT / "data" / "processed" / "test").resolve()
RUNS = ROOT / "runs"
CONFIG_PATH = ROOT / "analysis" / "contribution1" / "vocab_scoring_config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "reports" / "contribution1" / "vocab_scoring_test_results.json"
VOCAB = list(rr.VOCAB)
VARIANT = CONFIG["variant"]
GAMMA = 1.0
GATE = 0.18
NAMES = {
    "whisper_medium_lora_1337": "LoRA seed 1337",
    "whisper_medium_zeroshot_1337": "Unadapted Whisper",
    "whisper_medium_lora_2024": "LoRA seed 2024",
    "whisper_medium_lora_42": "LoRA seed 42",
}
WITH_BEAMS = ("whisper_medium_lora_1337", "whisper_medium_zeroshot_1337")


def test_path(path: str) -> Path:
    """Resolve an audio path and refuse anything outside the test partition."""
    p = Path(path)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    if not p.is_relative_to(TEST_DIR):
        raise SystemExit(f"refusing non-test audio: {p}")
    return p


def cmd_score(run_name: str) -> None:
    import soundfile as sf
    import torch
    import transformers

    from pdsr.data.dataset import load_split
    from pdsr.evaluate import _load_model_for_eval, _load_run_config
    from pdsr.utils.seeding import set_all_seeds

    if VARIANT not in vs.VARIANTS:
        raise SystemExit(f"config variant {VARIANT!r} is not pre-declared")
    run_dir = RUNS / run_name
    out = run_dir / f"vocab_scores_{SPLIT}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists: the test pass runs once per system")

    transformers.logging.set_verbosity_error()
    cfg, _ = _load_run_config(run_dir)
    set_all_seeds(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor, family = _load_model_for_eval(cfg, run_dir)
    if family != "whisper":
        raise SystemExit(f"{run_name} is not a Whisper run")
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()

    processed = Path(cfg.data.processed_dir)
    processed = processed if processed.is_absolute() else ROOT / processed
    dataset = load_split(processed, SPLIT)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def features(path: Path):
        wave, _sr = sf.read(path, dtype="float32")
        return processor.feature_extractor(
            [np.asarray(wave)], sampling_rate=16_000, return_tensors="pt"
        ).input_features

    # untimed warm-up on silence (no test audio is scored twice)
    vs.score_vocab(model, processor, features_silence(processor), VOCAB)
    sync()

    rows = []
    for i, row in enumerate(dataset):
        path = test_path(row["audio_path"])
        t0 = time.perf_counter()
        feats = features(path)
        t1 = time.perf_counter()
        sums, counts = vs.score_vocab(model, processor, feats, VOCAB)
        sync()
        t2 = time.perf_counter()
        rows.append(
            {
                "audio": dev.rel(path),
                "ref": row["text"],
                "v1": {w: round(s, 6) for w, s in zip(VOCAB, sums.tolist(), strict=True)},
                "n_tokens": dict(zip(VOCAB, counts.tolist(), strict=True)),
                "ms_features": round(1000 * (t1 - t0), 2),
                "ms_score": round(1000 * (t2 - t1), 2),
            }
        )
        if (i + 1) % 17 == 0:
            print(f"{run_name}: {i + 1}/{len(dataset)}", flush=True)

    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "run": run_name,
        "split": SPLIT,
        "n": len(rows),
        "variant": VARIANT,
        "device": device,
        "dtype": str(model.dtype),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "config_commit": git_commit(CONFIG_PATH),
        "scored_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / f"vocab_scores_{SPLIT}.meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8"
    )
    print(f"wrote {out} ({len(rows)} recordings x {len(VOCAB)} words)")


def features_silence(processor):
    return processor.feature_extractor(
        [np.zeros(16_000, dtype=np.float32)], sampling_rate=16_000, return_tensors="pt"
    ).input_features


def git_commit(path: Path) -> str:
    out = subprocess.run(
        ["git", "log", "-1", "--format=%h %cI", "--", str(path.relative_to(ROOT))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return out or "uncommitted"


def baselines(run: str) -> dict[str, dict]:
    """Per recording: beam-1 text (and re-ranker, gate signals where beam lists exist)."""
    import two_mode as tm

    out = {}
    if run in WITH_BEAMS:
        for r in dev.load_jsonl(RUNS / run / "beams_test.jsonl"):
            key = dev.rel(test_path(r["audio"]))
            out[key] = {
                "ref": r["ref"],
                "beam1_text": r["beams"][0]["text"],
                "reranker": rr.rerank(r["beams"], GAMMA)["word"],
                "reranker_lwo": tm.rerank_excluding(r["beams"], exclude=r["ref"])["word"],
                "gate_invocab": tm.best_vocab_similarity(r["beams"]),
                "gate_lwo": tm.best_vocab_similarity(r["beams"], exclude=r["ref"]),
            }
    else:
        for r in dev.load_jsonl(RUNS / run / "predictions.jsonl"):
            key = dev.rel(test_path(r["audio"]))
            out[key] = {"ref": r["ref"], "beam1_text": r["hyp"]}
    return out


def evaluate_run(run: str, rng) -> dict:
    from pdsr.metrics.wer_cer import wer

    scores = dev.load_jsonl(RUNS / run / f"vocab_scores_{SPLIT}.jsonl")
    base = baselines(run)
    if {r["audio"] for r in scores} != set(base):
        raise SystemExit(f"{run}: scored recordings differ from the baseline file")

    recs = []
    for r in scores:
        b = base[r["audio"]]
        if b["ref"] != r["ref"]:
            raise SystemExit(f"{run}: reference mismatch for {r['audio']}")
        s = vs.variant_scores(
            np.array([r["v1"][w] for w in VOCAB]),
            np.array([r["n_tokens"][w] for w in VOCAB]),
            VARIANT,
        )
        order = [w for w, _ in vs.ranked(s, VOCAB)]
        recs.append(
            {
                **b,
                "audio": r["audio"],
                "beam1": rr.norm(b["beam1_text"]),
                "pred": order[0],
                "rank_of_ref": 1 + order.index(r["ref"]),
                "lwo_pred": vs.predict(s, VOCAB, exclude=r["ref"]),
                "ms": r["ms_features"] + r["ms_score"],
            }
        )

    n = len(recs)
    refs = [x["ref"] for x in recs]
    word_of = {x["audio"]: x["ref"] for x in recs}
    right = {
        "beam1": [x["beam1"] == x["ref"] for x in recs],
        "scoring": [x["pred"] == x["ref"] for x in recs],
    }
    hyps = {"beam1": [x["beam1_text"] for x in recs], "scoring": [x["pred"] for x in recs]}
    if run in WITH_BEAMS:
        right["reranker"] = [x["reranker"] == x["ref"] for x in recs]
        hyps["reranker"] = [x["reranker"] for x in recs]
    systems = {
        k: {
            "exact": int(sum(right[k])),
            "acc": round(100 * sum(right[k]) / n, 1),
            "wer": round(wer(refs, hyps[k]), 1),
        }
        for k in hyps
    }

    def paired(base_key: str) -> dict:
        diff = {
            x["audio"]: float(b) - float(a)
            for x, a, b in zip(recs, right[base_key], right["scoring"], strict=True)
        }
        return {
            "fixed": [
                {"ref": x["ref"], "before": x[base_key], "after": x["pred"]}
                for x, a, b in zip(recs, right[base_key], right["scoring"], strict=True)
                if b and not a
            ],
            "broken": [
                {"ref": x["ref"], "before": x[base_key], "after": x["pred"]}
                for x, a, b in zip(recs, right[base_key], right["scoring"], strict=True)
                if a and not b
            ],
            "diff_pp": round(100 * float(np.mean(list(diff.values()))), 1),
            "ci95_pp": dev.word_bootstrap(diff, word_of, rng),
        }

    out = {
        "run": run,
        "name": NAMES[run],
        "n": n,
        "n_words": len(set(refs)),
        "systems": systems,
        "vs_beam1": paired("beam1"),
        "ref_rank": {
            "top1": sum(x["rank_of_ref"] == 1 for x in recs),
            "top3": sum(x["rank_of_ref"] <= 3 for x in recs),
            "top5": sum(x["rank_of_ref"] <= 5 for x in recs),
        },
        "errors": [
            {
                "ref": x["ref"],
                "pred": x["pred"],
                "beam1": x["beam1"],
                "rank_of_ref": x["rank_of_ref"],
            }
            for x in recs
            if x["pred"] != x["ref"]
        ],
        "timing_ms": {
            "total_median": round(float(np.median([x["ms"] for x in recs])), 1),
            "total_p90": round(float(np.percentile([x["ms"] for x in recs], 90)), 1),
        },
    }
    if run in WITH_BEAMS:
        out["vs_reranker"] = paired("reranker")

        def auto(gate_key, pick):
            return sum((pick(x) if x[gate_key] >= GATE else x["beam1"]) == x["ref"] for x in recs)

        out["auto"] = {
            "invocab_reranker": auto("gate_invocab", lambda x: x["reranker"]),
            "invocab_scoring": auto("gate_invocab", lambda x: x["pred"]),
            "lwo_reranker": auto("gate_lwo", lambda x: x["reranker_lwo"]),
            "lwo_scoring": auto("gate_lwo", lambda x: x["lwo_pred"]),
            "lwo_forced_pick_right": sum(x["lwo_pred"] == x["ref"] for x in recs),
        }
    return out


def cmd_evaluate() -> None:
    rng = np.random.default_rng(CONFIG["bootstrap"]["seed"])
    order = [CONFIG["systems"]["primary"], *CONFIG["systems"]["secondary"]]
    runs = [evaluate_run(run, rng) for run in order]
    results = {
        "split": SPLIT,
        "variant": VARIANT,
        "config": CONFIG,
        "config_commit": git_commit(CONFIG_PATH),
        "script_commit": git_commit(Path(__file__).resolve()),
        "scored_at": {
            r["run"]: json.loads(
                (RUNS / r["run"] / f"vocab_scores_{SPLIT}.meta.json").read_text(encoding="utf-8")
            )["scored_at"]
            for r in runs
        },
        "runs": runs,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in runs:
        s, vb = r["systems"], r["vs_beam1"]
        line = (
            f"{r['name']}: beam 1 {s['beam1']['exact']}/{r['n']}, scoring {s['scoring']['exact']}/{r['n']} "
            f"(fixed {len(vb['fixed'])}, broken {len(vb['broken'])}, {vb['diff_pp']:+.1f} pp {vb['ci95_pp']})"
        )
        if "vs_reranker" in r:
            vr = r["vs_reranker"]
            line += f"; re-ranker {s['reranker']['exact']}/{r['n']} ({vr['diff_pp']:+.1f} pp {vr['ci95_pp']})"
        print(line)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "score":
        cmd_score(sys.argv[2])
    elif sys.argv[1:] == ["evaluate"]:
        cmd_evaluate()
    else:
        raise SystemExit(__doc__)
