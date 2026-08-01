"""Pydantic schema for experiment configs (03_EXPERIMENTS.md §2, 04_PIPELINE.md §3).

Unknown keys are rejected everywhere (``extra="forbid"``) so a typo in a YAML
fails loudly instead of silently training with a default.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pdsr.utils.io import read_yaml
from pdsr.utils.logging import get_logger

logger = get_logger(__name__)

# The results tables in 03_EXPERIMENTS.md assume this effective batch size.
PAPER_EFFECTIVE_BATCH = 16


class ModelSection(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    key: str
    language: str | None = None  # Whisper only
    task: str | None = None  # Whisper only


class AdaptationSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["none", "lora", "adalora", "top_n_ft"]
    r: int = 8
    init_r: int | None = None  # AdaLoRA only
    target_r: int | None = None  # AdaLoRA only
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "out_proj"]
    )
    top_n: int | None = None  # top_n_ft only
    # AdaLoRA budget schedule - defaults are the calibrated values from
    # 02_MODELS.md §4; total_step is always filled at runtime by the trainer.
    tinit: int = 200
    tfinal: int = 1000
    delta_t: int = 10
    beta1: float = 0.85
    beta2: float = 0.85


class DataSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    processed_dir: Path = Path("data/processed")
    train_split: str = "train"
    dev_split: str = "dev"
    test_split: str = "test"
    augment: bool = False


class TrainSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = 3
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 1.0e-4
    warmup_ratio: float = 0.10
    weight_decay: float = 0.0
    scheduler: str = "cosine"
    eval_every: int = 200
    save_every: int = 200
    early_stop_patience: int | None = 3
    fp16: bool = True
    bf16: bool = False
    # Recompute activations in backward: ~2x less VRAM, identical math.
    # Required for whisper-medium at batch 8 on <=16 GB GPUs (measured).
    gradient_checkpointing: bool = False


class EvalSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    beam_size: int = 5  # Whisper only; wav2vec2 uses greedy CTC
    temperature: float = 0.0
    compute_semantic_score: bool = True


class LoggingSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["tensorboard", "wandb"] = "tensorboard"
    project: str = "pdsr"


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    run_id: str
    seed: int = 1337
    model: ModelSection
    adaptation: AdaptationSection
    data: DataSection = DataSection()
    train: TrainSection = TrainSection()
    eval: EvalSection = EvalSection()
    logging: LoggingSection = LoggingSection()

    @model_validator(mode="after")
    def _validate_cross_field(self) -> "RunConfig":
        a = self.adaptation
        if a.type == "adalora" and (a.init_r is None or a.target_r is None):
            raise ValueError("adaptation.type=adalora requires init_r and target_r")
        if a.type == "top_n_ft" and a.top_n is None:
            raise ValueError("adaptation.type=top_n_ft requires top_n")
        # Whisper decoding is undefined without forced language/task tokens
        # (03_EXPERIMENTS.md §6 lists this as a real failure mode).
        if self.model.key.startswith("whisper") and (
            self.model.language is None or self.model.task is None
        ):
            raise ValueError("Whisper configs require model.language and model.task")
        effective = self.train.batch_size * self.train.grad_accum
        if effective != PAPER_EFFECTIVE_BATCH:
            logger.warning(
                "effective batch %d (batch_size=%d x grad_accum=%d) differs from the "
                "paper-table assumption of %d",
                effective,
                self.train.batch_size,
                self.train.grad_accum,
                PAPER_EFFECTIVE_BATCH,
            )
        return self


def load_config(path: Path) -> RunConfig:
    """Load and validate a YAML experiment config.

    Args:
        path: Path to a config YAML (e.g. ``configs/whisper_medium_adalora.yaml``).

    Returns:
        The validated ``RunConfig``.

    Raises:
        pydantic.ValidationError: On unknown keys or invalid combinations.
        FileNotFoundError: If the file does not exist.
    """
    return RunConfig.model_validate(read_yaml(Path(path)))


def dump_resolved_config(cfg: RunConfig) -> dict:
    """Serialize a validated config for saving into a run directory.

    The saved file reflects CLI overrides (e.g. ``--seed``), not just the
    input YAML - required by 04_PIPELINE.md §7. Paths are stored in POSIX
    form so a run dir written on Windows still loads on Linux (Kaggle/Colab).
    """
    data = cfg.model_dump(mode="json")
    data["data"]["processed_dir"] = cfg.data.processed_dir.as_posix()
    return data
