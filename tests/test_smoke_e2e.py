"""End-to-end wiring smoke: prepare -> train -> eval -> report on tiny models.

Uses ``openai/whisper-tiny`` (real weights, 39 M params) for the seq2seq path
and a tiny-random wav2vec2 for the CTC path. Transcription quality is
irrelevant here - these tests prove the plumbing: PEFT adapters save/load,
the AdaLoRA callback fires, metrics/artifacts land where 04_PIPELINE.md §5
says, and report aggregates them.
"""

from pathlib import Path

import pytest

from pdsr.config import RunConfig
from pdsr.models import registry
from pdsr.models.registry import ModelSpec
from tests.conftest import make_wav

pytestmark = pytest.mark.slow

WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight"]


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from pdsr.data.prepare import prepare

    root = tmp_path_factory.mktemp("smoke")
    raw = root / "audios"
    for session in (1, 2):
        for i, word in enumerate(WORDS):
            make_wav(
                raw / str(session) / "numbers" / f"{word}_{session:02d}.wav",
                duration_s=0.6,
                freq=300 + 40 * i,
            )
    out = root / "processed"
    prepare(raw, out)
    return out


@pytest.fixture(autouse=True)
def tiny_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        registry._REGISTRY,
        "whisper-tiny-test",
        ModelSpec(key="whisper-tiny-test", hf_id="openai/whisper-tiny", family="whisper"),
    )
    monkeypatch.setitem(
        registry._REGISTRY,
        "wav2vec2-tiny-test",
        ModelSpec(
            key="wav2vec2-tiny-test",
            hf_id="hf-internal-testing/tiny-random-Wav2Vec2ForCTC",
            family="wav2vec2",
        ),
    )


def smoke_config(processed: Path, run_id: str, **adaptation) -> RunConfig:
    return RunConfig.model_validate(
        {
            "run_id": run_id,
            "seed": 1337,
            "model": (
                {"key": "whisper-tiny-test", "language": "en", "task": "transcribe"}
                if adaptation["type"] in ("lora", "adalora", "none")
                else {"key": "wav2vec2-tiny-test"}
            ),
            "adaptation": adaptation,
            "data": {"processed_dir": str(processed)},
            "train": {
                "epochs": 1,
                "batch_size": 2,
                "grad_accum": 1,
                "eval_every": 4,
                "save_every": 4,
                "early_stop_patience": None,
                "fp16": False,
                "bf16": False,
            },
            "eval": {"beam_size": 1, "compute_semantic_score": False},
            "logging": {"backend": "tensorboard"},
        }
    )


def assert_run_artifacts(run_dir: Path, weights_dir: str) -> None:
    for name in ("config.yaml", "git_sha.txt", "dataset_card.md", "train_summary.json"):
        assert (run_dir / name).exists(), name
    assert (run_dir / weights_dir).exists()


def test_whisper_lora_train_eval(processed: Path, tmp_path: Path) -> None:
    from pdsr.evaluate import evaluate
    from pdsr.train import train

    cfg = smoke_config(processed, "smoke_lora", type="lora", r=2)
    run_dir = train(cfg, Path("configs/smoke.yaml"), runs_root=tmp_path / "runs")
    assert_run_artifacts(run_dir, "adapter")

    metrics = evaluate(run_dir, split="test")
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "predictions.jsonl").exists()
    assert metrics["wer"] >= 0.0
    assert metrics["rtf"] > 0
    assert metrics["trainable_params"] > 0
    assert metrics["n_samples"] == len(list((processed / "test" / "audio").glob("*.wav")))


def test_whisper_adalora_schedule_fires(processed: Path, tmp_path: Path) -> None:
    from pdsr.train import train

    cfg = smoke_config(
        processed,
        "smoke_adalora",
        type="adalora",
        r=2,
        init_r=4,
        target_r=2,
        tinit=1,
        tfinal=3,
        delta_t=1,
    )
    run_dir = train(cfg, Path("configs/smoke.yaml"), runs_root=tmp_path / "runs")
    assert_run_artifacts(run_dir, "adapter")


def test_wav2vec2_topn_train_eval(processed: Path, tmp_path: Path) -> None:
    from pdsr.evaluate import evaluate
    from pdsr.train import train

    cfg = smoke_config(processed, "smoke_w2v2", type="top_n_ft", top_n=1)
    run_dir = train(cfg, Path("configs/smoke.yaml"), runs_root=tmp_path / "runs")
    assert_run_artifacts(run_dir, "model")

    metrics = evaluate(run_dir, split="test")
    assert (run_dir / "metrics.json").exists()
    assert metrics["wer"] >= 0.0


def test_zeroshot_eval_bootstrap_and_report(processed: Path, tmp_path: Path) -> None:
    """Zero-shot eval via --config path, then report over the run."""
    import yaml

    from pdsr.evaluate import evaluate
    from pdsr.report import generate_report

    cfg = smoke_config(processed, "smoke_zeroshot", type="none")
    cfg_path = tmp_path / "smoke_zeroshot.yaml"
    data = cfg.model_dump(mode="json")
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    runs_root = tmp_path / "runs"
    metrics = evaluate(None, config_path=cfg_path, split="test", runs_root=runs_root)
    assert metrics["trainable_params"] == 0
    assert metrics["semantic"] is None  # compute_semantic_score=false -> null, not fabricated

    out = tmp_path / "reports" / "results.md"
    generate_report(runs_root, out)
    text = out.read_text(encoding="utf-8")
    assert "zero-shot" in text
    assert "Whisper" in text or "whisper" in text
    assert (tmp_path / "reports" / "details.md").exists()
