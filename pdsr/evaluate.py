"""Evaluation: load a run (or a zero-shot config), transcribe a split, write metrics.

Per-sample generation (batch size 1) is intentional: RTF must reflect honest
per-utterance latency (03_EXPERIMENTS.md §3), and 74 test clips make batching
unnecessary.
"""

import time
from pathlib import Path

from pdsr.config import RunConfig, load_config
from pdsr.data.dataset import load_split
from pdsr.metrics.rtf import rtf as compute_rtf
from pdsr.metrics.wer_cer import cer, wer, wer_per_sample
from pdsr.models.registry import resolve
from pdsr.models.wav2vec2_finetune import load_wav2vec2
from pdsr.models.whisper_peft import count_trainable, load_whisper
from pdsr.train import make_run_dir, write_dataset_card
from pdsr.utils.io import read_json, write_json, write_jsonl
from pdsr.utils.logging import get_logger
from pdsr.utils.seeding import set_all_seeds

logger = get_logger(__name__)


def _load_run_config(run_dir: Path) -> tuple[RunConfig, str]:
    resolved = read_json_or_yaml(run_dir / "config.yaml")
    config_path = resolved.pop("config_path", "unknown").replace("\\", "/")
    # Tolerate run dirs written before paths were stored in POSIX form
    if isinstance(resolved.get("data", {}).get("processed_dir"), str):
        resolved["data"]["processed_dir"] = resolved["data"]["processed_dir"].replace("\\", "/")
    return RunConfig.model_validate(resolved), config_path


def read_json_or_yaml(path: Path) -> dict:
    from pdsr.utils.io import read_yaml

    return read_yaml(path)


def _load_model_for_eval(cfg: RunConfig, run_dir: Path):
    """Return (model, processor, family) with adapters/fine-tuned weights applied."""
    spec = resolve(cfg.model.key)
    if spec.family == "whisper":
        model, processor = load_whisper(spec, cfg.model.language, cfg.model.task)
        if cfg.adaptation.type in ("lora", "adalora"):
            from peft import PeftModel

            adapter_dir = run_dir / "adapter"
            if not adapter_dir.exists():
                raise FileNotFoundError(f"{adapter_dir} not found — train this config first")
            model = PeftModel.from_pretrained(model, adapter_dir)
            model = model.merge_and_unload()  # merged inference: no adapter overhead in RTF
        elif cfg.adaptation.type != "none":
            raise ValueError(f"unsupported whisper adaptation {cfg.adaptation.type!r}")
        return model, processor, "whisper"

    if cfg.adaptation.type == "top_n_ft":
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        model_dir = run_dir / "model"
        if not model_dir.exists():
            raise FileNotFoundError(f"{model_dir} not found — train this config first")
        model = Wav2Vec2ForCTC.from_pretrained(model_dir)
        processor = Wav2Vec2Processor.from_pretrained(model_dir)
    elif cfg.adaptation.type == "none":
        model, processor = load_wav2vec2(spec)
    else:
        raise ValueError(f"unsupported wav2vec2 adaptation {cfg.adaptation.type!r}")
    return model, processor, "wav2vec2"


def _transcribe_whisper(model, processor, waveform, device, beam_size: int) -> str:
    import torch

    inputs = processor.feature_extractor(
        [waveform], sampling_rate=16_000, return_tensors="pt"
    ).input_features.to(device=device, dtype=model.dtype)
    with torch.no_grad():
        ids = model.generate(
            inputs,
            num_beams=beam_size,
            do_sample=False,
            max_new_tokens=128,
        )
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def _transcribe_wav2vec2(model, processor, waveform, device) -> str:
    import torch

    inputs = processor(
        [waveform], sampling_rate=16_000, return_tensors="pt", padding=True
    ).input_values.to(device)
    with torch.no_grad():
        logits = model(inputs).logits
    ids = logits.argmax(dim=-1)
    return processor.batch_decode(ids)[0].strip()


def evaluate(
    run_dir: Path | None,
    config_path: Path | None = None,
    split: str = "test",
    runs_root: Path = Path("runs"),
) -> dict:
    """Evaluate a run directory (or bootstrap one from a zero-shot config).

    Args:
        run_dir: Existing run directory holding config + weights. If ``None``,
            ``config_path`` must point at a zero-shot config and a fresh run
            dir is created (zero-shot rows have no training step).
        config_path: Config YAML for zero-shot bootstrap.
        split: Manifest split to score.

    Returns:
        The metrics dict (also written to the run directory).
    """
    import numpy as np
    import soundfile as sf
    import torch

    if run_dir is not None and config_path is not None:
        raise ValueError(
            "--run and --config are mutually exclusive; --config is only for "
            "bootstrapping zero-shot rows"
        )
    if run_dir is None:
        if config_path is None:
            raise ValueError("provide --run or --config")
        cfg = load_config(config_path)
        if cfg.adaptation.type != "none":
            raise ValueError(
                "eval --config is only for zero-shot rows; fine-tuned rows must be "
                "trained first, then evaluated with --run"
            )
        run_dir = make_run_dir(cfg, runs_root, config_path)
        write_dataset_card(cfg, run_dir)
        cfg_source = Path(config_path).as_posix()
    else:
        run_dir = Path(run_dir)
        cfg, cfg_source = _load_run_config(run_dir)

    set_all_seeds(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor, family = _load_model_for_eval(cfg, run_dir)
    model = model.to(device).eval()
    trainable_params, total_params, trainable_pct = count_trainable(model)

    dataset = load_split(cfg.data.processed_dir, split)
    logger.info(
        "evaluating %s on %s (%d samples, device=%s)", run_dir.name, split, len(dataset), device
    )

    refs: list[str] = []
    hyps: list[str] = []
    times: list[float] = []
    durations: list[float] = []
    predictions: list[dict] = []

    # Untimed warm-up: absorbs one-time CUDA/cuBLAS/allocator setup so the
    # first timed sample doesn't bias the mean RTF (03_EXPERIMENTS.md §3).
    warmup_wave = np.zeros(16_000, dtype=np.float32)
    if family == "whisper":
        _transcribe_whisper(model, processor, warmup_wave, device, cfg.eval.beam_size)
    else:
        _transcribe_wav2vec2(model, processor, warmup_wave, device)
    if device == "cuda":
        torch.cuda.synchronize()

    for row in dataset:
        waveform, _sr = sf.read(row["audio_path"], dtype="float32")
        waveform = np.asarray(waveform)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        if family == "whisper":
            hyp = _transcribe_whisper(model, processor, waveform, device, cfg.eval.beam_size)
        else:
            hyp = _transcribe_wav2vec2(model, processor, waveform, device)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        refs.append(row["text"])
        hyps.append(hyp)
        times.append(elapsed)
        durations.append(row["duration_s"])
        predictions.append(
            {
                "audio": row["audio_path"],
                "ref": row["text"],
                "hyp": hyp,
                "wer_per_sample": round(wer_per_sample(row["text"], hyp), 1),
            }
        )

    semantic = None
    if cfg.eval.compute_semantic_score:
        from pdsr.metrics.semantic import semantic_score

        semantic = round(semantic_score(refs, hyps), 3)
    else:
        logger.warning("compute_semantic_score=false — 'semantic' will be null in metrics.json")

    summary_path = run_dir / "train_summary.json"
    train_summary = read_json(summary_path) if summary_path.exists() else {}
    if cfg.adaptation.type != "none":
        # For PEFT runs the merged eval model hides adapter counts; report the
        # training-time numbers, which are the ones the paper table needs.
        trainable_params = train_summary.get("trainable_params", trainable_params)
        total_params = train_summary.get("total_params", total_params)
        trainable_pct = train_summary.get("trainable_pct", trainable_pct)
    else:
        trainable_params, trainable_pct = 0, 0.0

    metrics = {
        "run_id": run_dir.name,
        "config_path": cfg_source,
        "seed": cfg.seed,
        "split": split,
        "n_samples": len(dataset),
        "wer": round(wer(refs, hyps), 1),
        "cer": round(cer(refs, hyps), 1),
        "semantic": semantic,
        "rtf": round(compute_rtf(times, durations), 2),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(float(trainable_pct), 2),
        "train_time_s": train_summary.get("train_time_s", 0),
        "peak_gpu_gb": train_summary.get("peak_gpu_gb"),
        "n_seeds": 1,
        "device": device,
    }

    metrics_name = "metrics.json" if split == "test" else f"metrics_{split}.json"
    write_json(run_dir / metrics_name, metrics)
    predictions_name = "predictions.jsonl" if split == "test" else f"predictions_{split}.jsonl"
    write_jsonl(run_dir / predictions_name, predictions)
    logger.info(
        "%s %s: WER %.1f%% | CER %.1f%% | semantic %s | RTF %.2f",
        run_dir.name,
        split,
        metrics["wer"],
        metrics["cer"],
        metrics["semantic"],
        metrics["rtf"],
    )
    return metrics
