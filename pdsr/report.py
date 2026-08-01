"""Aggregate run metrics into the results tables (03_EXPERIMENTS.md §4, 04 §6).

Groups every ``runs/*/metrics.json`` by config, averages across seeds, and
emits ``results.md`` (paper table) plus ``details.md`` (per-seed appendix).
Numbers come only from metrics files that exist - nothing is fabricated.
"""

import statistics
from pathlib import Path

from pdsr.utils.io import read_json
from pdsr.utils.logging import get_logger

logger = get_logger(__name__)

MODEL_LABELS = {
    "whisper-medium": "Whisper-medium",
    "wav2vec2-large": "wav2vec2-large",
}


def _adaptation_label(cfg: dict) -> str:
    a = cfg["adaptation"]
    label = {
        "none": "zero-shot",
        "lora": f"LoRA r={a.get('r', '?')}",
        "adalora": "AdaLoRA",
        "top_n_ft": f"top-{a.get('top_n', '?')} FT",
    }[a["type"]]
    if cfg.get("data", {}).get("augment"):
        label += " + aug"
    return label


def _collect(runs_root: Path) -> list[dict]:
    runs = []
    for metrics_path in sorted(runs_root.glob("*/metrics.json")):
        run_dir = metrics_path.parent
        entry = {"metrics": read_json(metrics_path), "run_dir": run_dir}
        from pdsr.utils.io import read_yaml

        cfg_path = run_dir / "config.yaml"
        if not cfg_path.exists():
            logger.warning("skipping %s: no config.yaml", run_dir)
            continue
        entry["config"] = read_yaml(cfg_path)
        dev_metrics = run_dir / "metrics_dev.json"
        if dev_metrics.exists():
            entry["dev_wer_eval"] = read_json(dev_metrics)["wer"]
        summary = run_dir / "train_summary.json"
        entry["dev_wer_train"] = (
            read_json(summary).get("best_dev_wer") if summary.exists() else None
        )
        runs.append(entry)
    return runs


def _group_dev_wers(group: list[dict]) -> list[float | None]:
    """Dev WERs for one config, from a single consistent source.

    ``metrics_dev.json`` (post-hoc beam eval) is used only when every seed
    has one; otherwise the in-training best dev WER is used for all seeds -
    mixing the two quantities in one mean would be meaningless.
    """
    if all("dev_wer_eval" in r for r in group):
        return [r["dev_wer_eval"] for r in group]
    if any("dev_wer_eval" in r for r in group):
        logger.warning(
            "%s: metrics_dev.json exists for some seeds only - using in-training "
            "dev WER for all seeds for consistency",
            group[0]["config"].get("run_id", "?"),
        )
    return [r["dev_wer_train"] for r in group]


def _fmt(values: list[float | None], decimals: int) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.{decimals}f}"
    mean = statistics.mean(vals)
    std = statistics.stdev(vals)
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def generate_report(runs_root: Path, out_path: Path) -> None:
    """Write ``results.md`` and ``details.md``.

    Raises:
        FileNotFoundError: If no completed runs (metrics.json) exist yet.
    """
    runs = _collect(runs_root)
    if not runs:
        raise FileNotFoundError(
            f"no runs with metrics.json under {runs_root} - evaluate something first"
        )

    # Group by the config's run_id, not the raw config_path string: the same
    # experiment run on Windows and Linux (or via absolute vs relative
    # --config) records different path strings but the same run_id.
    groups: dict[str, list[dict]] = {}
    for run in runs:
        groups.setdefault(run["config"].get("run_id", run["metrics"]["config_path"]), []).append(
            run
        )

    header = (
        "| Model | Adaptation | Trainable % | Dev WER | Test WER | Test CER | Semantic | RTF |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    detail_rows = []
    for group_key, group in sorted(groups.items()):
        cfg = group[0]["config"]
        model_label = MODEL_LABELS.get(cfg["model"]["key"], cfg["model"]["key"])
        adaptation = _adaptation_label(cfg)
        n_seeds = len(group)
        if cfg["adaptation"]["type"] != "none" and n_seeds < 3:
            logger.warning(
                "%s has only %d seed(s) - 03_EXPERIMENTS.md §5 requires 3 for the paper",
                group_key,
                n_seeds,
            )
        trainable_pct = _fmt([r["metrics"]["trainable_pct"] for r in group], 1)
        dev_wer = "-" if cfg["adaptation"]["type"] == "none" else _fmt(_group_dev_wers(group), 1)
        rows.append(
            f"| {model_label} | {adaptation} | {trainable_pct} % | {dev_wer} | "
            f"{_fmt([r['metrics']['wer'] for r in group], 1)} | "
            f"{_fmt([r['metrics']['cer'] for r in group], 1)} | "
            f"{_fmt([r['metrics']['semantic'] for r in group], 3)} | "
            f"{_fmt([r['metrics']['rtf'] for r in group], 2)} |"
            f" <!-- n_seeds={n_seeds} -->"
        )
        for run in sorted(group, key=lambda r: r["metrics"]["seed"]):
            m = run["metrics"]
            semantic = m["semantic"] if m["semantic"] is not None else "-"
            peak_gpu = m["peak_gpu_gb"] if m["peak_gpu_gb"] is not None else "-"
            detail_rows.append(
                f"| {model_label} | {adaptation} | {m['seed']} | "
                f"{m['wer']:.1f} | {m['cer']:.1f} | "
                f"{semantic} | {m['rtf']:.2f} | "
                f"{m['train_time_s']} | {peak_gpu} |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "# Results\n\n"
        "Mean ± std across seeds where multiple seeds exist; seed counts are "
        "annotated as HTML comments per row.\n\n" + header + "\n".join(rows) + "\n",
        encoding="utf-8",
    )

    details_path = out_path.parent / "details.md"
    details_header = (
        "| Model | Adaptation | Seed | Test WER | Test CER | Semantic | RTF | "
        "Train time (s) | Peak GPU (GB) |\n|---|---|---|---|---|---|---|---|---|\n"
    )
    details_path.write_text(
        "# Per-seed details\n\n" + details_header + "\n".join(detail_rows) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "wrote %s and %s (%d configs, %d runs)", out_path, details_path, len(groups), len(runs)
    )
