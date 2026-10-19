"""Full-vocabulary scoring, Phase 3: development evaluation (IMPROVEMENT_PLAN.md).

Development partition only (80 recordings). Nothing here reads a test-partition
file: every audio path is checked to lie under data/processed/dev, and only
beams_dev.jsonl files are opened.

Commands (run from the repo root, one Whisper job at a time on the GPU):
  score <run>   score all 185 words for every development recording with the
                run's model (fp16 on CUDA, loaded as nutq_server does); save
                runs/<run>/vocab_scores_dev.jsonl with timings and the greedy
                consistency check
  evaluate      read the saved scores and beams of the four systems and write
                reports/contribution1/vocab_scoring_dev_results.json

Systems: unadapted Whisper-medium and LoRA seed 1337 (as in Chapter 5), LoRA
seeds 2024 and 42 as a stability check.

Variants V1 and V2 only (pre-declared in the plan). Selection rule (plan): the
variant with the higher exact-word accuracy for LoRA seed 1337 on development;
on a tie, V2.

Strong / unsure threshold for Nutq (development only). Rule fixed here, before
any score was computed: a recording is shown as a strong match when the margin
(best minus second-best score, selected variant) is at least t. Treating strong
as a guess of "right" and unsure as a guess of "wrong", t is the value that
gets the most development recordings of LoRA seed 1337 right (strong and right,
or unsure and wrong); on a tie, the lowest such t (fewest extra taps). Only
values that occur as margins are considered, plus 0.

Paired differences use the word-resampled percentile bootstrap of
analysis/adaptation/seed_analysis.py: words are resampled with replacement and
all development recordings of a drawn word come along (10,000 resamples).
"""

import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "followup"))

import reranker as rr
import vocab_scoring as vs

SPLIT = "dev"
DEV_DIR = (ROOT / "data" / "processed" / "dev").resolve()
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "contribution1" / "vocab_scoring_dev_results.json"
SYSTEMS = [
    ("Unadapted Whisper", "whisper_medium_zeroshot_1337"),
    ("LoRA seed 1337", "whisper_medium_lora_1337"),
    ("LoRA seed 2024", "whisper_medium_lora_2024"),
    ("LoRA seed 42", "whisper_medium_lora_42"),
]
PRIMARY = "whisper_medium_lora_1337"
VOCAB = list(rr.VOCAB)
GAMMA = 1.0  # frozen re-ranker
GATE = 0.18  # Chapter 8 routing gate, pre-registered (stage3_gate.py)
SEED = 20261019
N_BOOT = 10000


def dev_path(path: str) -> Path:
    """Resolve an audio path and refuse anything outside the development partition."""
    p = Path(path)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    if not p.is_relative_to(DEV_DIR):
        raise SystemExit(f"refusing non-development audio: {p}")
    return p


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


# ---- score (GPU) ------------------------------------------------------------


def cmd_score(run_name: str) -> None:
    import soundfile as sf
    import torch
    import transformers

    from pdsr.data.dataset import load_split
    from pdsr.evaluate import _load_model_for_eval, _load_run_config
    from pdsr.utils.seeding import set_all_seeds

    transformers.logging.set_verbosity_error()
    run_dir = RUNS / run_name
    cfg, _ = _load_run_config(run_dir)
    set_all_seeds(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor, family = _load_model_for_eval(cfg, run_dir)
    if family != "whisper":
        raise SystemExit(f"{run_name} is not a Whisper run")
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()  # as export_beams.py and nutq_server

    processed = Path(cfg.data.processed_dir)
    processed = processed if processed.is_absolute() else ROOT / processed
    dataset = load_split(processed, SPLIT)
    labels = vs.label_ids(processor.tokenizer, VOCAB)
    word_of_sequence = {tuple(ids): w for w, ids in zip(VOCAB, labels, strict=True)}

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def features(path: Path):
        wave, _sr = sf.read(path, dtype="float32")
        return processor.feature_extractor(
            [np.asarray(wave)], sampling_rate=16_000, return_tensors="pt"
        ).input_features

    # untimed warm-up on the first recording
    first = features(dev_path(dataset[0]["audio_path"]))
    vs.score_vocab(model, processor, first, VOCAB)
    vs.greedy_logprob(model, processor, first)
    sync()

    out_rows = []
    for i, row in enumerate(dataset):
        path = dev_path(row["audio_path"])
        t0 = time.perf_counter()
        feats = features(path)
        t1 = time.perf_counter()
        sums, counts = vs.score_vocab(model, processor, feats, VOCAB)
        sync()
        t2 = time.perf_counter()
        seq, greedy_lp, _n = vs.greedy_logprob(model, processor, feats)
        greedy_word = word_of_sequence.get(tuple(seq))
        v1 = dict(zip(VOCAB, sums.tolist(), strict=True))
        out_rows.append(
            {
                "audio": rel(path),
                "ref": row["text"],
                "v1": {w: round(s, 6) for w, s in v1.items()},
                "n_tokens": dict(zip(VOCAB, counts.tolist(), strict=True)),
                "ms_features": round(1000 * (t1 - t0), 2),
                "ms_score": round(1000 * (t2 - t1), 2),
                "greedy": {
                    "text": processor.tokenizer.decode(seq, skip_special_tokens=True).strip(),
                    "word": greedy_word,
                    "logprob": round(greedy_lp, 6),
                    "v1_of_word": round(v1[greedy_word], 6) if greedy_word else None,
                },
            }
        )
        if (i + 1) % 20 == 0:
            print(f"{run_name}: {i + 1}/{len(dataset)}", flush=True)

    out = run_dir / f"vocab_scores_{SPLIT}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "run": run_name,
        "split": SPLIT,
        "n": len(out_rows),
        "device": device,
        "dtype": str(model.dtype),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scored_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / f"vocab_scores_{SPLIT}.meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8"
    )
    print(f"wrote {out} ({len(out_rows)} recordings x {len(VOCAB)} words)")


# ---- evaluate (CPU) -----------------------------------------------------------


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def word_bootstrap(diff: dict[str, float], word_of: dict[str, str], rng) -> list[float]:
    """Percentile 95% interval of the mean paired difference, resampling words."""
    by_word = defaultdict(list)
    for k, w in word_of.items():
        by_word[w].append(k)
    words = sorted(by_word)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(len(words), len(words), replace=True)
        vals = [diff[k] for i in pick for k in by_word[words[i]]]
        boots.append(100 * float(np.mean(vals)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(float(lo), 1), round(float(hi), 1)]


def threshold_table(margins: list[float], right: list[bool]) -> list[dict]:
    rows = []
    for t in sorted({0.0, *margins}):
        strong = [m >= t for m in margins]
        rows.append(
            {
                "t": round(t, 6),
                "strong": sum(strong),
                "strong_right": sum(s and r for s, r in zip(strong, right, strict=True)),
                "unsure": len(margins) - sum(strong),
                "unsure_wrong": sum(
                    (not s) and (not r) for s, r in zip(strong, right, strict=True)
                ),
            }
        )
    for r in rows:
        r["agree"] = r["strong_right"] + r["unsure_wrong"]
    return rows


def pick_threshold(table: list[dict]) -> dict:
    best = max(r["agree"] for r in table)
    return min((r for r in table if r["agree"] == best), key=lambda r: r["t"])


def evaluate_run(name: str, run: str, rng) -> dict:
    import two_mode as tm

    from pdsr.metrics.wer_cer import wer

    scores = load_jsonl(RUNS / run / f"vocab_scores_{SPLIT}.jsonl")
    beams = {rel(dev_path(r["audio"])): r for r in load_jsonl(RUNS / run / "beams_dev.jsonl")}
    if {r["audio"] for r in scores} != set(beams):
        raise SystemExit(f"{run}: scored recordings differ from beams_dev.jsonl")

    recs = []
    for r in scores:
        b = beams[r["audio"]]
        if b["ref"] != r["ref"]:
            raise SystemExit(f"{run}: reference mismatch for {r['audio']}")
        sums = np.array([r["v1"][w] for w in VOCAB])
        counts = np.array([r["n_tokens"][w] for w in VOCAB])
        rec = {
            "audio": r["audio"],
            "ref": r["ref"],
            "beam1_text": b["beams"][0]["text"],
            "beam1": rr.norm(b["beams"][0]["text"]),
            "reranker": rr.rerank(b["beams"], GAMMA)["word"],
            "reranker_lwo": tm.rerank_excluding(b["beams"], exclude=r["ref"])["word"],
            "ref_in_beams": r["ref"] in {rr.norm(x["text"]) for x in b["beams"]},
            "gate_invocab": tm.best_vocab_similarity(b["beams"]),
            "gate_lwo": tm.best_vocab_similarity(b["beams"], exclude=r["ref"]),
            "ms_features": r["ms_features"],
            "ms_score": r["ms_score"],
            "greedy": r["greedy"],
        }
        for v in vs.VARIANTS:
            s = vs.variant_scores(sums, counts, v)
            order = vs.ranked(s, VOCAB)
            rec[v] = {
                "pred": order[0][0],
                "margin": order[0][1] - order[1][1],
                "top3": [w for w, _ in order[:3]],
                "rank_of_ref": 1 + [w for w, _ in order].index(r["ref"]),
                "lwo_pred": vs.predict(s, VOCAB, exclude=r["ref"]),
                "lwo_margin": vs.margin(s, VOCAB, exclude=r["ref"]),
            }
        recs.append(rec)

    n = len(recs)
    refs = [x["ref"] for x in recs]
    word_of = {x["audio"]: x["ref"] for x in recs}
    hyps = {
        "beam1": [x["beam1_text"] for x in recs],
        "reranker": [x["reranker"] for x in recs],
        **{v: [x[v]["pred"] for x in recs] for v in vs.VARIANTS},
    }
    right = {
        "beam1": [x["beam1"] == x["ref"] for x in recs],
        "reranker": [x["reranker"] == x["ref"] for x in recs],
        **{v: [x[v]["pred"] == x["ref"] for x in recs] for v in vs.VARIANTS},
    }
    systems = {
        k: {
            "exact": int(sum(right[k])),
            "acc": round(100 * sum(right[k]) / n, 1),
            "wer": round(wer(refs, hyps[k]), 1),
        }
        for k in hyps
    }

    variants = {}
    for v in vs.VARIANTS:
        out = {}
        for base in ("beam1", "reranker"):
            fixed = [
                {"ref": x["ref"], "before": x[base], "after": x[v]["pred"]}
                for x, a, b in zip(recs, right[base], right[v], strict=True)
                if b and not a
            ]
            broken = [
                {"ref": x["ref"], "before": x[base], "after": x[v]["pred"]}
                for x, a, b in zip(recs, right[base], right[v], strict=True)
                if a and not b
            ]
            diff = {
                x["audio"]: float(b) - float(a)
                for x, a, b in zip(recs, right[base], right[v], strict=True)
            }
            out[f"vs_{base}"] = {
                "fixed": fixed,
                "broken": broken,
                "diff_pp": round(100 * float(np.mean(list(diff.values()))), 1),
                "ci95_pp": word_bootstrap(diff, word_of, rng),
            }
        ranks = [x[v]["rank_of_ref"] for x in recs]
        out["ref_rank"] = {
            "top1": sum(r == 1 for r in ranks),
            "top3": sum(r <= 3 for r in ranks),
            "top5": sum(r <= 5 for r in ranks),
        }
        out["errors"] = [
            {
                "ref": x["ref"],
                "pred": x[v]["pred"],
                "rank_of_ref": x[v]["rank_of_ref"],
                "beam1": x["beam1"],
                "margin": round(x[v]["margin"], 4),
            }
            for x in recs
            if x[v]["pred"] != x["ref"]
        ]
        margins = [x[v]["margin"] for x in recs]
        out["margin"] = {
            "right": [round(m, 4) for m, ok in zip(margins, right[v], strict=True) if ok],
            "wrong": [round(m, 4) for m, ok in zip(margins, right[v], strict=True) if not ok],
            "lwo": [round(x[v]["lwo_margin"], 4) for x in recs],
        }
        out["threshold_table"] = threshold_table(margins, right[v])

        # Leave-word-out and Chapter 8 Auto mode (gate unchanged, 0.18)
        def auto(gate_key, vocab_pick):
            return sum(
                (vocab_pick(x) if x[gate_key] >= GATE else x["beam1"]) == x["ref"] for x in recs
            )

        out["lwo"] = {
            "forced_pick_right": sum(x[v]["lwo_pred"] == x["ref"] for x in recs),
            "auto_invocab_scorer": auto("gate_invocab", lambda x, v=v: x[v]["pred"]),
            "auto_lwo_scorer": auto("gate_lwo", lambda x, v=v: x[v]["lwo_pred"]),
        }
        variants[v] = out

    lwo_reference = {
        "auto_invocab_reranker": sum(
            (x["reranker"] if x["gate_invocab"] >= GATE else x["beam1"]) == x["ref"] for x in recs
        ),
        "auto_lwo_reranker": sum(
            (x["reranker_lwo"] if x["gate_lwo"] >= GATE else x["beam1"]) == x["ref"] for x in recs
        ),
        "free_mode_right": systems["beam1"]["exact"],
        "gate_invocab_to_vocab": sum(x["gate_invocab"] >= GATE for x in recs),
        "gate_lwo_to_free": sum(x["gate_lwo"] < GATE for x in recs),
    }

    checked = [x["greedy"] for x in recs if x["greedy"]["word"]]
    diffs = [abs(g["logprob"] - g["v1_of_word"]) for g in checked]
    total_ms = [x["ms_features"] + x["ms_score"] for x in recs]
    return {
        "name": name,
        "run": run,
        "n": n,
        "n_words": len(set(refs)),
        "beam1_errors": n - systems["beam1"]["exact"],
        "beam1_errors_with_ref_in_beams": sum(
            x["ref_in_beams"] for x, ok in zip(recs, right["beam1"], strict=True) if not ok
        ),
        "systems": systems,
        "variants": variants,
        "lwo_reference": lwo_reference,
        "greedy_check": {
            "n_greedy_is_vocab_word": len(checked),
            "max_abs_diff": round(max(diffs), 5) if diffs else None,
            "median_abs_diff": round(float(np.median(diffs)), 5) if diffs else None,
            "greedy_word_equals_v1_pick": sum(
                g["word"] == x["V1"]["pred"]
                for x, g in ((x, x["greedy"]) for x in recs)
                if g["word"]
            ),
        },
        "timing_ms": {
            "features_median": round(float(np.median([x["ms_features"] for x in recs])), 1),
            "score_median": round(float(np.median([x["ms_score"] for x in recs])), 1),
            "total_median": round(float(np.median(total_ms)), 1),
            "total_p90": round(float(np.percentile(total_ms, 90)), 1),
            "total_max": round(float(max(total_ms)), 1),
        },
        "recordings": [
            {
                "ref": x["ref"],
                "beam1": x["beam1"],
                "reranker": x["reranker"],
                **{
                    v: {k: x[v][k] for k in ("pred", "margin", "top3", "rank_of_ref")}
                    for v in vs.VARIANTS
                },
            }
            for x in recs
        ],
    }


def cmd_evaluate() -> None:
    rng = np.random.default_rng(SEED)
    runs = [evaluate_run(name, run, rng) for name, run in SYSTEMS]
    primary = next(r for r in runs if r["run"] == PRIMARY)
    v1, v2 = (primary["systems"][v]["exact"] for v in vs.VARIANTS)
    selected = "V1" if v1 > v2 else "V2"
    rule = f"LoRA seed 1337 exact-word accuracy on development: V1 {v1}, V2 {v2}; " + (
        "V1 is higher" if v1 > v2 else ("V2 is higher" if v2 > v1 else "tie, so V2")
    )
    threshold = pick_threshold(primary["variants"][selected]["threshold_table"])
    applied = {}
    for r in runs:
        m = r["variants"][selected]["margin"]
        t = threshold["t"]
        applied[r["run"]] = {
            "strong_right": sum(x >= t for x in m["right"]),
            "strong_wrong": sum(x >= t for x in m["wrong"]),
            "unsure_right": sum(x < t for x in m["right"]),
            "unsure_wrong": sum(x < t for x in m["wrong"]),
            "lwo_flagged_unsure": sum(x < t for x in m["lwo"]),
        }
    results = {
        "split": SPLIT,
        "vocabulary_size": len(VOCAB),
        "variants": list(vs.VARIANTS),
        "selection": {"selected": selected, "rule": rule},
        "threshold": {"variant": selected, **threshold, "applied": applied},
        "bootstrap": {
            "unit": "word (all recordings of a drawn word)",
            "resamples": N_BOOT,
            "seed": SEED,
        },
        "gate": GATE,
        "gamma": GAMMA,
        "runs": runs,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"selection: {selected} ({rule})")
    print(f"strong/unsure threshold ({selected}, LoRA 1337): margin >= {threshold['t']:.4f}")
    for r in runs:
        s = r["systems"]
        print(
            f"\n{r['name']} ({r['n']} recordings): beam 1 {s['beam1']['exact']}, re-ranker {s['reranker']['exact']}, "
            f"V1 {s['V1']['exact']}, V2 {s['V2']['exact']}; time {r['timing_ms']['total_median']} ms median"
        )
        for v in vs.VARIANTS:
            vb = r["variants"][v]["vs_beam1"]
            print(
                f"  {v} vs beam 1: fixed {len(vb['fixed'])} broken {len(vb['broken'])} "
                f"diff {vb['diff_pp']:+.1f} pp {vb['ci95_pp']}"
            )
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "score" and len(sys.argv) == 3:
        cmd_score(sys.argv[2])
    elif sys.argv[1:] == ["evaluate"]:
        cmd_evaluate()
    else:
        raise SystemExit(__doc__)
