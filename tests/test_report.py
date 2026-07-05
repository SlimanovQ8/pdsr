"""Tests for pdsr.report — aggregation and table formatting from fake run dirs.

The metrics values here are synthetic test fixtures for formatting logic,
never real experimental results.
"""

from pathlib import Path

import pytest

from pdsr.report import generate_report
from pdsr.utils.io import write_json, write_yaml


def make_run(
    runs: Path,
    run_id: str,
    config_path: str,
    seed: int,
    wer: float,
    adaptation: str = "lora",
    best_dev_wer: float | None = 20.0,
) -> None:
    run_dir = runs / f"{run_id}_{seed}"
    run_dir.mkdir(parents=True)
    write_yaml(
        run_dir / "config.yaml",
        {
            # run_id is the config-level id shared across seeds — the report
            # groups by it, so all seeds of one config land in one table row
            "run_id": run_id,
            "seed": seed,
            "config_path": config_path,
            "model": {"key": "whisper-medium", "language": "en", "task": "transcribe"},
            "adaptation": {"type": adaptation, "r": 8},
            "data": {"augment": False},
        },
    )
    write_json(
        run_dir / "metrics.json",
        {
            "run_id": run_id,
            "config_path": config_path,
            "seed": seed,
            "split": "test",
            "n_samples": 74,
            "wer": wer,
            "cer": wer / 2,
            "semantic": 0.9,
            "rtf": 0.5,
            "trainable_params": 1000,
            "total_params": 100000,
            "trainable_pct": 1.0,
            "train_time_s": 100,
            "peak_gpu_gb": 10.0,
            "n_seeds": 1,
        },
    )
    write_json(
        run_dir / "train_summary.json",
        {"trained": adaptation != "none", "best_dev_wer": best_dev_wer},
    )


def test_multi_seed_mean_std(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for seed, wer in [(1337, 20.0), (2024, 22.0), (42, 24.0)]:
        make_run(runs, "lora", "configs/lora.yaml", seed, wer)
    out = tmp_path / "reports" / "results.md"
    generate_report(runs, out)
    text = out.read_text(encoding="utf-8")
    assert "22.0 ± 2.0" in text  # mean ± sample std of 20/22/24
    assert "n_seeds=3" in text
    assert (tmp_path / "reports" / "details.md").exists()


def test_grouping_survives_mixed_config_path_strings(tmp_path: Path) -> None:
    """Windows vs Linux path strings for the same config must land in ONE row."""
    runs = tmp_path / "runs"
    make_run(runs, "lora", "configs\\lora.yaml", 1337, 20.0)
    make_run(runs, "lora", "configs/lora.yaml", 2024, 22.0)
    make_run(runs, "lora", "/kaggle/working/configs/lora.yaml", 42, 24.0)
    out = tmp_path / "results.md"
    generate_report(runs, out)
    text = out.read_text(encoding="utf-8")
    assert "n_seeds=3" in text
    assert "n_seeds=1" not in text


def test_zero_shot_dev_wer_dash(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_run(
        runs,
        "zeroshot",
        "configs/zeroshot.yaml",
        1337,
        50.0,
        adaptation="none",
        best_dev_wer=None,
    )
    out = tmp_path / "results.md"
    generate_report(runs, out)
    row = next(line for line in out.read_text(encoding="utf-8").splitlines() if "zero-shot" in line)
    assert "| — |" in row


def test_missing_seeds_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    runs = tmp_path / "runs"
    make_run(runs, "lora", "configs/lora.yaml", 1337, 20.0)
    with caplog.at_level("WARNING", logger="pdsr"):
        generate_report(runs, tmp_path / "results.md")
    assert any("only 1 seed" in r.message for r in caplog.records)


def test_no_runs_raises(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    with pytest.raises(FileNotFoundError):
        generate_report(tmp_path / "runs", tmp_path / "results.md")


def test_details_per_seed_rows(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for seed, wer in [(42, 20.0), (1337, 22.0)]:
        make_run(runs, "lora", "configs/lora.yaml", seed, wer)
    generate_report(runs, tmp_path / "results.md")
    details = (tmp_path / "details.md").read_text(encoding="utf-8")
    assert details.count("| whisper-medium |".replace("whisper", "Whisper")) == 2
