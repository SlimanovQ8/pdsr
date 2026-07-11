"""Training entry point: config -> trained run directory (04_PIPELINE.md §4).

Uses HF ``Seq2SeqTrainer`` for Whisper and ``Trainer`` for wav2vec 2.0 — no
hand-rolled loops. Best checkpoint is selected by dev WER, not loss.
"""

import math
import time
from pathlib import Path

from pdsr.config import RunConfig, dump_resolved_config
from pdsr.data.dataset import (
    DataCollatorCTCWithPadding,
    DataCollatorSpeechSeq2SeqWithPadding,
    attach_wav2vec2_transform,
    attach_whisper_transform,
    load_split,
)
from pdsr.metrics.wer_cer import cer, wer
from pdsr.models.registry import resolve
from pdsr.models.wav2vec2_finetune import apply_top_n_finetune, load_wav2vec2
from pdsr.models.whisper_peft import (
    apply_adalora,
    apply_lora,
    count_trainable,
    load_whisper,
)
from pdsr.utils.io import get_git_sha, read_json, write_json, write_yaml
from pdsr.utils.logging import add_file_handler, get_logger
from pdsr.utils.seeding import set_all_seeds

logger = get_logger(__name__)


def make_run_dir(cfg: RunConfig, runs_root: Path, config_path: Path) -> Path:
    """Create ``runs/<run_id>_<seed>/`` with provenance files.

    Raises:
        FileExistsError: If the run dir already holds results — a finished
            run is never silently overwritten.
    """
    run_dir = runs_root / f"{cfg.run_id}_{cfg.seed}"
    sentinels = ("metrics.json", "adapter", "model", "train_summary.json")
    if any((run_dir / name).exists() for name in sentinels):
        raise FileExistsError(
            f"{run_dir} already contains results — delete it or use a new run_id/seed"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "git_sha.txt").write_text(get_git_sha() + "\n", encoding="utf-8")
    resolved = dump_resolved_config(cfg)
    # POSIX form so a run dir written on Windows stays loadable on Kaggle/Colab
    resolved["config_path"] = Path(config_path).as_posix()
    write_yaml(run_dir / "config.yaml", resolved)
    add_file_handler(run_dir / "train.log")
    return run_dir


def write_dataset_card(cfg: RunConfig, run_dir: Path) -> None:
    """Write ``dataset_card.md`` (01_DATA.md §11) from the train manifest."""
    from pdsr.utils.io import read_jsonl

    manifest = cfg.data.processed_dir / cfg.data.train_split / "manifest.jsonl"
    rows = read_jsonl(manifest)
    total_min = sum(r["duration_s"] for r in rows) / 60
    categories: dict[str, int] = {}
    sessions: dict[int, int] = {}
    for r in rows:
        categories[r["category"]] = categories.get(r["category"], 0) + 1
        sessions[r["session"]] = sessions.get(r["session"], 0) + 1

    hashes_path = cfg.data.processed_dir / "split_hashes.json"
    hashes = read_json(hashes_path) if hashes_path.exists() else {}

    lines = [
        "# Dataset card",
        "",
        f"- Train files: {len(rows)}",
        f"- Train duration: {total_min:.1f} min",
        f"- Augmentation: {cfg.data.augment}",
        "",
        "## Category distribution (train)",
        "",
        *[f"- {c}: {n}" for c, n in sorted(categories.items())],
        "",
        "## Session distribution (train)",
        "",
        *[f"- session {s}: {n}" for s, n in sorted(sessions.items())],
        "",
        "## Split hashes",
        "",
        "```json",
        *__import__("json").dumps(hashes, indent=2).splitlines(),
        "```",
        "",
    ]
    (run_dir / "dataset_card.md").write_text("\n".join(lines), encoding="utf-8")


def _training_args_common(cfg: RunConfig, run_dir: Path, use_cuda: bool, total_steps: int) -> dict:
    import os

    fp16 = cfg.train.fp16 and use_cuda
    if cfg.train.fp16 and not use_cuda:
        logger.warning("fp16 requested but no CUDA device found — training in fp32")
    report_to = [cfg.logging.backend]
    if cfg.logging.backend == "wandb" and not os.environ.get("WANDB_API_KEY"):
        logger.warning("logging.backend=wandb but WANDB_API_KEY unset — using tensorboard")
        report_to = ["tensorboard"]
    # transformers 5.x deprecations: warmup_ratio and logging_dir are being
    # removed — express warmup in steps and route TensorBoard via the env var.
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(run_dir / "tb")
    return {
        "output_dir": str(run_dir / "checkpoints"),
        "per_device_train_batch_size": cfg.train.batch_size,
        "per_device_eval_batch_size": cfg.train.batch_size,
        "gradient_accumulation_steps": cfg.train.grad_accum,
        "learning_rate": cfg.train.lr,
        "warmup_steps": int(cfg.train.warmup_ratio * total_steps),
        "weight_decay": cfg.train.weight_decay,
        "lr_scheduler_type": cfg.train.scheduler,
        "num_train_epochs": cfg.train.epochs,
        "eval_strategy": "steps",
        "eval_steps": cfg.train.eval_every,
        "save_strategy": "steps",
        "save_steps": cfg.train.save_every,
        "save_total_limit": 2,
        "logging_steps": 25,
        "load_best_model_at_end": True,
        "metric_for_best_model": "wer",
        "greater_is_better": False,
        "gradient_checkpointing": cfg.train.gradient_checkpointing,
        "fp16": fp16,
        "bf16": cfg.train.bf16 and use_cuda,
        "seed": cfg.seed,
        "report_to": report_to,
        "remove_unused_columns": False,  # required: features come from set_transform
        "dataloader_num_workers": 0,  # Windows-safe; raise on Linux if IO-bound
        "label_names": ["labels"],
    }


def total_optimizer_steps(n_train: int, cfg: RunConfig) -> int:
    steps_per_epoch = math.ceil(n_train / (cfg.train.batch_size * cfg.train.grad_accum))
    return steps_per_epoch * cfg.train.epochs


def _adalora_callback():
    """Callback driving AdaLoRA's budget schedule inside HF Trainer.

    peft's documented order is backward -> optimizer.step() ->
    update_and_allocate -> zero_grad: the rank masks must be applied AFTER
    the optimizer step, or the step immediately un-zeroes the pruned entries.
    ``on_optimizer_step`` fires post-step but before ``zero_grad``, so the
    importance EMAs still see gradients. Non-finite grads (fp16 overflow
    steps) are skipped so they cannot permanently corrupt the EMAs.
    """
    import torch
    from transformers import TrainerCallback

    class AdaLoraCallback(TrainerCallback):
        def on_optimizer_step(self, args, state, control, model=None, **kwargs):
            grads_finite = all(
                torch.isfinite(p.grad).all()
                for n, p in model.named_parameters()
                if "lora_" in n and p.grad is not None
            )
            if grads_finite:
                model.base_model.update_and_allocate(state.global_step)
            else:
                logger.warning(
                    "step %d: non-finite lora grads, skipping AdaLoRA update", state.global_step
                )

    return AdaLoraCallback()


def train(cfg: RunConfig, config_path: Path, runs_root: Path = Path("runs")) -> Path:
    """Run one training job and return the run directory."""
    set_all_seeds(cfg.seed)
    import torch

    run_dir = make_run_dir(cfg, runs_root, config_path)
    write_dataset_card(cfg, run_dir)

    if cfg.adaptation.type == "none":
        logger.info(
            "adaptation type is 'none' (zero-shot) — nothing to train; "
            "run: python -m pdsr eval --run %s",
            run_dir,
        )
        write_json(
            run_dir / "train_summary.json",
            {
                "trained": False,
                "train_time_s": 0,
                "peak_gpu_gb": None,
                "n_train_samples": 0,
                "best_dev_wer": None,
            },
        )
        return run_dir

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    spec = resolve(cfg.model.key)
    train_ds = load_split(cfg.data.processed_dir, cfg.data.train_split)
    dev_ds = load_split(cfg.data.processed_dir, cfg.data.dev_split)
    n_train = len(train_ds)
    total_steps = total_optimizer_steps(n_train, cfg)
    logger.info(
        "%d train / %d dev samples, %d total optimizer steps", n_train, len(dev_ds), total_steps
    )
    if cfg.train.eval_every > total_steps:
        logger.warning(
            "eval_every=%d exceeds total steps %d — dev will never be evaluated during "
            "training and early stopping cannot work",
            cfg.train.eval_every,
            total_steps,
        )

    callbacks = []
    if cfg.train.early_stop_patience:
        from transformers import EarlyStoppingCallback

        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=cfg.train.early_stop_patience)
        )

    if spec.family == "whisper":
        trainer, processor = _build_whisper_trainer(
            cfg, spec, run_dir, train_ds, dev_ds, total_steps, callbacks, use_cuda
        )
    else:
        trainer, processor = _build_wav2vec2_trainer(
            cfg, spec, run_dir, train_ds, dev_ds, total_steps, callbacks, use_cuda
        )

    trainable, total, pct = count_trainable(trainer.model)
    start = time.perf_counter()
    trainer.train()
    train_time_s = round(time.perf_counter() - start, 1)

    # Persist the best model (selected by dev WER via load_best_model_at_end)
    if cfg.adaptation.type in ("lora", "adalora"):
        trainer.model.save_pretrained(run_dir / "adapter")
    else:
        trainer.model.save_pretrained(run_dir / "model")
        processor.save_pretrained(run_dir / "model")

    best_dev_wer = None
    for entry in reversed(trainer.state.log_history):
        if "eval_wer" in entry:
            best_dev_wer = trainer.state.best_metric
            break

    peak_gpu_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_cuda else None
    write_json(
        run_dir / "train_summary.json",
        {
            "trained": True,
            "train_time_s": train_time_s,
            "peak_gpu_gb": peak_gpu_gb,
            "n_train_samples": n_train,
            "total_optimizer_steps": total_steps,
            "trainable_params": trainable,
            "total_params": total,
            "trainable_pct": round(pct, 2),
            "best_dev_wer": best_dev_wer,
        },
    )
    logger.info("training done in %.1f min; best dev WER %s", train_time_s / 60, best_dev_wer)
    return run_dir


def _make_whisper_compute_metrics(processor):
    def compute_metrics(pred):
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = processor.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": wer(refs, hyps), "cer": cer(refs, hyps)}

    return compute_metrics


def _make_ctc_compute_metrics(processor):
    def compute_metrics(pred):
        import numpy as np

        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_ids = pred.predictions
        if pred_ids.ndim == 3:  # logits slipped through without preprocessing
            pred_ids = np.argmax(pred_ids, axis=-1)
        # The eval loop concatenates variable-length batches padded with -100;
        # left unmasked those decode to literal "<unk>" words and inflate WER.
        pred_ids = pred_ids.copy()
        pred_ids[pred_ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.batch_decode(pred_ids)
        refs = processor.batch_decode(label_ids, group_tokens=False)
        return {"wer": wer(refs, hyps), "cer": cer(refs, hyps)}

    return compute_metrics


def _build_whisper_trainer(cfg, spec, run_dir, train_ds, dev_ds, total_steps, callbacks, use_cuda):
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    model, processor = load_whisper(spec, cfg.model.language, cfg.model.task)
    decoder_start_token_id = model.config.decoder_start_token_id
    if cfg.adaptation.type == "lora":
        model = apply_lora(model, cfg.adaptation)
    elif cfg.adaptation.type == "adalora":
        model = apply_adalora(model, cfg.adaptation, total_steps)
        callbacks = [*callbacks, _adalora_callback()]
    else:
        raise ValueError(f"unsupported adaptation {cfg.adaptation.type!r} for whisper")

    if cfg.train.gradient_checkpointing:
        # PEFT + checkpointing: inputs must require grad so the recomputed
        # graph reaches the frozen backbone's adapter weights.
        model.enable_input_require_grads()

    train_transformed = attach_whisper_transform(train_ds, processor, augment=cfg.data.augment)
    dev_transformed = attach_whisper_transform(dev_ds, processor, augment=False)

    args = Seq2SeqTrainingArguments(
        **_training_args_common(cfg, run_dir, use_cuda, total_steps),
        predict_with_generate=True,
        generation_max_length=128,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_transformed,
        eval_dataset=dev_transformed,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor, decoder_start_token_id),
        compute_metrics=_make_whisper_compute_metrics(processor),
        callbacks=callbacks,
        processing_class=processor.feature_extractor,
    )
    return trainer, processor


def _build_wav2vec2_trainer(cfg, spec, run_dir, train_ds, dev_ds, total_steps, callbacks, use_cuda):
    from transformers import Trainer, TrainingArguments

    model, processor = load_wav2vec2(spec)
    if cfg.adaptation.type != "top_n_ft":
        raise ValueError(f"unsupported adaptation {cfg.adaptation.type!r} for wav2vec2")
    model = apply_top_n_finetune(model, cfg.adaptation.top_n)
    if cfg.train.gradient_checkpointing:
        model.enable_input_require_grads()

    train_transformed = attach_wav2vec2_transform(train_ds, processor, augment=cfg.data.augment)
    dev_transformed = attach_wav2vec2_transform(dev_ds, processor, augment=False)

    def preprocess_logits(logits, labels):
        import torch as _torch

        if isinstance(logits, tuple):
            logits = logits[0]
        return _torch.argmax(logits, dim=-1)

    args = TrainingArguments(**_training_args_common(cfg, run_dir, use_cuda, total_steps))
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_transformed,
        eval_dataset=dev_transformed,
        data_collator=DataCollatorCTCWithPadding(processor),
        compute_metrics=_make_ctc_compute_metrics(processor),
        preprocess_logits_for_metrics=preprocess_logits,
        callbacks=callbacks,
        processing_class=processor.feature_extractor,
    )
    return trainer, processor
