"""Tests for pdsr.config - written before the schema, per 04_PIPELINE.md §12.2."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from pdsr.config import RunConfig, load_config


def base_cfg() -> dict[str, Any]:
    """A fully valid AdaLoRA config mirroring 03_EXPERIMENTS.md §2."""
    return {
        "run_id": "whisper_medium_adalora",
        "seed": 1337,
        "model": {"key": "whisper-medium", "language": "en", "task": "transcribe"},
        "adaptation": {
            "type": "adalora",
            "r": 8,
            "init_r": 12,
            "target_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj"],
            "top_n": None,
        },
        "data": {
            "processed_dir": "data/processed",
            "train_split": "train",
            "dev_split": "dev",
            "test_split": "test",
            "augment": False,
        },
        "train": {
            "epochs": 3,
            "batch_size": 8,
            "grad_accum": 2,
            "lr": 1.0e-4,
            "warmup_ratio": 0.10,
            "weight_decay": 0.0,
            "scheduler": "cosine",
            "eval_every": 200,
            "save_every": 200,
            "early_stop_patience": 3,
            "fp16": True,
            "bf16": False,
        },
        "eval": {"beam_size": 5, "temperature": 0.0, "compute_semantic_score": True},
        "logging": {"backend": "tensorboard", "project": "pdsr"},
    }


def write_cfg(tmp_path: Path, cfg: dict[str, Any]) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def test_valid_config_loads(tmp_path: Path) -> None:
    cfg = load_config(write_cfg(tmp_path, base_cfg()))
    assert cfg.run_id == "whisper_medium_adalora"
    assert cfg.seed == 1337
    assert cfg.model.key == "whisper-medium"
    assert cfg.adaptation.type == "adalora"
    assert cfg.adaptation.init_r == 12
    assert cfg.data.processed_dir == Path("data/processed")
    assert cfg.train.lr == pytest.approx(1e-4)
    assert cfg.eval.beam_size == 5


def test_unknown_top_level_key_rejected(tmp_path: Path) -> None:
    cfg = base_cfg()
    cfg["surprise"] = 1
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, cfg))


def test_unknown_nested_key_rejected(tmp_path: Path) -> None:
    cfg = base_cfg()
    cfg["train"]["momentum"] = 0.9
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, cfg))


def test_adalora_requires_init_r_and_target_r(tmp_path: Path) -> None:
    cfg = base_cfg()
    cfg["adaptation"]["init_r"] = None
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, cfg))
    cfg = base_cfg()
    cfg["adaptation"]["target_r"] = None
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, cfg))


def test_top_n_ft_requires_top_n(tmp_path: Path) -> None:
    cfg = base_cfg()
    cfg["run_id"] = "wav2vec2_large_top4ft"
    cfg["model"] = {"key": "wav2vec2-large"}
    cfg["adaptation"]["type"] = "top_n_ft"
    cfg["adaptation"]["top_n"] = None
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, cfg))


def test_lora_does_not_require_init_r(tmp_path: Path) -> None:
    cfg = base_cfg()
    cfg["adaptation"]["type"] = "lora"
    cfg["adaptation"]["init_r"] = None
    cfg["adaptation"]["target_r"] = None
    assert load_config(write_cfg(tmp_path, cfg)).adaptation.type == "lora"


def test_whisper_requires_language_and_task(tmp_path: Path) -> None:
    cfg = base_cfg()
    cfg["model"]["language"] = None
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, cfg))
    cfg = base_cfg()
    del cfg["model"]["task"]
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, cfg))


def test_wav2vec2_does_not_require_language(tmp_path: Path) -> None:
    cfg = base_cfg()
    cfg["run_id"] = "wav2vec2_large_zeroshot"
    cfg["model"] = {"key": "wav2vec2-large"}
    cfg["adaptation"]["type"] = "none"
    cfg["adaptation"]["init_r"] = None
    cfg["adaptation"]["target_r"] = None
    loaded = load_config(write_cfg(tmp_path, cfg))
    assert loaded.model.language is None


def test_zero_shot_adaptation_none_valid(tmp_path: Path) -> None:
    cfg = base_cfg()
    cfg["run_id"] = "whisper_medium_zeroshot"
    cfg["adaptation"]["type"] = "none"
    assert load_config(write_cfg(tmp_path, cfg)).adaptation.type == "none"


def test_effective_batch_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = base_cfg()
    cfg["train"]["batch_size"] = 4
    cfg["train"]["grad_accum"] = 2  # effective 8, paper table assumes 16
    with caplog.at_level("WARNING", logger="pdsr"):
        load_config(write_cfg(tmp_path, cfg))
    assert any("effective batch" in r.message.lower() for r in caplog.records)


def test_run_config_direct_construction() -> None:
    cfg = RunConfig.model_validate(base_cfg())
    assert cfg.adaptation.tinit == 200  # AdaLoRA schedule default from 02_MODELS.md §4
    assert cfg.adaptation.tfinal == 1000
