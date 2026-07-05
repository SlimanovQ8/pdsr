"""Typer CLI — the single entry point ``python -m pdsr`` (04_PIPELINE.md §2)."""

from pathlib import Path

import typer

app = typer.Typer(
    name="pdsr",
    help="Personalized Dysarthric Speech Recognition pipeline.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)


@app.callback()
def _startup() -> None:
    from dotenv import load_dotenv

    load_dotenv()


@app.command()
def prepare(
    raw: Path = typer.Option(..., help="Raw recordings root (read-only)"),
    out: Path = typer.Option(Path("data/processed"), help="Processed output dir"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing output"),
) -> None:
    """Convert raw WAVs to processed splits and manifests."""
    from pdsr.data.prepare import prepare as run_prepare

    hashes = run_prepare(raw, out, force=force)
    typer.echo(
        f"done: {hashes['n_train']} train / {hashes['n_dev']} dev / "
        f"{hashes['n_test']} test (assignment {hashes['assignment_sha1'][:12]})"
    )


@app.command()
def train(
    config: Path = typer.Option(..., help="Experiment config YAML"),
    seed: int | None = typer.Option(None, help="Override config seed"),
    runs: Path = typer.Option(Path("runs"), help="Runs root directory"),
) -> None:
    """Train a config (LoRA / AdaLoRA / top-n FT)."""
    from pdsr.config import load_config
    from pdsr.train import train as run_train

    cfg = load_config(config)
    if seed is not None:
        cfg = cfg.model_copy(update={"seed": seed})
    run_dir = run_train(cfg, config, runs_root=runs)
    typer.echo(f"run directory: {run_dir}")


@app.command()
def eval(
    run: Path | None = typer.Option(None, help="Run directory to evaluate"),
    config: Path | None = typer.Option(None, help="Zero-shot config YAML (creates a run dir)"),
    split: str = typer.Option("test", help="Split to evaluate"),
    runs: Path = typer.Option(Path("runs"), help="Runs root (for --config mode)"),
) -> None:
    """Evaluate a run (or a zero-shot config) on a split."""
    if run is not None and config is not None:
        typer.echo(
            "--run and --config are mutually exclusive; --config is only for zero-shot evaluation",
            err=True,
        )
        raise typer.Exit(2)

    from pdsr.evaluate import evaluate as run_eval

    metrics = run_eval(run, config_path=config, split=split, runs_root=runs)
    typer.echo(
        f"WER {metrics['wer']:.1f}% | CER {metrics['cer']:.1f}% | "
        f"semantic {metrics['semantic']} | RTF {metrics['rtf']:.2f}"
    )


@app.command()
def report(
    runs: Path = typer.Option(Path("runs"), help="Runs root directory"),
    out: Path = typer.Option(Path("reports/results.md"), help="Output markdown"),
) -> None:
    """Aggregate all runs into the final results table."""
    from pdsr.report import generate_report

    generate_report(runs, out)
    typer.echo(f"wrote {out}")


@app.command()
def inspect(
    run: Path = typer.Option(..., help="Run directory"),
    n: int = typer.Option(20, help="Number of predictions to show"),
) -> None:
    """Show sample predictions from a run."""
    from pdsr.utils.io import read_jsonl

    predictions = run / "predictions.jsonl"
    if not predictions.exists():
        typer.echo(f"{predictions} not found — evaluate the run first", err=True)
        raise typer.Exit(1)
    rows = read_jsonl(predictions)
    worst = sorted(rows, key=lambda r: -r["wer_per_sample"])[:n]
    typer.echo(f"{len(rows)} predictions; showing {len(worst)} worst by per-sample WER:")
    for row in worst:
        typer.echo(f"  ref={row['ref']!r:<20} hyp={row['hyp']!r:<24} wer={row['wer_per_sample']}")


@app.command()
def export(
    run: Path = typer.Option(..., help="Run directory with a PEFT adapter"),
    out: Path = typer.Option(Path("deploy"), help="Export destination"),
    merge: bool = typer.Option(False, "--merge", help="Merge adapter into base weights"),
) -> None:
    """Merge a PEFT adapter into a standalone checkpoint for deployment."""
    if not merge:
        typer.echo("only --merge export is supported; pass --merge", err=True)
        raise typer.Exit(1)

    from pdsr.evaluate import _load_model_for_eval, _load_run_config

    cfg, _ = _load_run_config(run)
    model, processor, family = _load_model_for_eval(cfg, run)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    processor.save_pretrained(out)
    typer.echo(f"exported merged {family} checkpoint to {out}")


if __name__ == "__main__":
    app()
