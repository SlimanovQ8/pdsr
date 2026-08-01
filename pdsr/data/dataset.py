"""Manifest -> Hugging Face Dataset wrappers and padding collators.

Audio is loaded lazily per batch via ``set_transform`` so the full corpus is
never held in memory, and augmentation (train only) happens on the raw
waveform before feature extraction.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from datasets import Dataset

from pdsr.data.augment import apply_augmentation, build_augmenter
from pdsr.data.prepare import TARGET_SR
from pdsr.utils.io import read_jsonl
from pdsr.utils.logging import get_logger

logger = get_logger(__name__)


def load_split(processed_dir: Path, split: str) -> Dataset:
    """Load one split's manifest as a Dataset with absolute audio paths.

    Args:
        processed_dir: Output of ``pdsr prepare`` (contains train/dev/test).
        split: Split directory name.

    Raises:
        FileNotFoundError: If the manifest is missing - never fabricate data.
    """
    manifest = Path(processed_dir) / split / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found - run `python -m pdsr prepare` first")
    rows = read_jsonl(manifest)
    for row in rows:
        row["audio_path"] = str((manifest.parent / row["audio_path"]).resolve())
    logger.info("loaded %s: %d samples", manifest, len(rows))
    return Dataset.from_list(rows)


def _load_waveform(path: str) -> np.ndarray:
    samples, sr = sf.read(path, dtype="float32")
    if sr != TARGET_SR:
        raise ValueError(f"{path} is {sr} Hz; processed audio must be {TARGET_SR} Hz")
    return samples


def attach_whisper_transform(dataset: Dataset, processor: Any, augment: bool = False) -> Dataset:
    """Attach a lazy transform producing Whisper ``input_features`` + ``labels``."""
    augmenter = build_augmenter() if augment else None

    def transform(batch: dict[str, list]) -> dict[str, list]:
        waves = [_load_waveform(p) for p in batch["audio_path"]]
        if augmenter is not None:
            waves = [apply_augmentation(augmenter, w, TARGET_SR) for w in waves]
        features = processor.feature_extractor(
            waves, sampling_rate=TARGET_SR, return_tensors="np"
        ).input_features
        labels = processor.tokenizer(batch["text"]).input_ids
        return {"input_features": list(features), "labels": labels}

    dataset.set_transform(transform)
    return dataset


def attach_wav2vec2_transform(dataset: Dataset, processor: Any, augment: bool = False) -> Dataset:
    """Attach a lazy transform producing wav2vec2 ``input_values`` + ``labels``.

    The 960h CTC tokenizer's vocabulary is uppercase, so transcripts are
    uppercased here; metric normalization lowercases both sides again.
    """
    augmenter = build_augmenter() if augment else None

    def transform(batch: dict[str, list]) -> dict[str, list]:
        waves = [_load_waveform(p) for p in batch["audio_path"]]
        if augmenter is not None:
            waves = [apply_augmentation(augmenter, w, TARGET_SR) for w in waves]
        inputs = processor(waves, sampling_rate=TARGET_SR)
        labels = processor.tokenizer([t.upper() for t in batch["text"]]).input_ids
        return {"input_values": inputs.input_values, "labels": labels}

    dataset.set_transform(transform)
    return dataset


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pads Whisper log-Mel features and label ids separately (04_PIPELINE.md §4).

    Label padding is replaced with -100 so it is ignored by the loss. The
    leading ``<|startoftranscript|>`` is stripped from labels because the
    model's ``shift_tokens_right`` re-prepends it - leaving it in would train
    on a double-SOT prompt that never occurs at generation time. The strip
    must compare against ``decoder_start_token_id`` (50258), NOT
    ``bos_token_id`` (which for Whisper is ``<|endoftext|>``, 50257).
    """

    processor: Any
    decoder_start_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.decoder_start_token_id is None:
            self.decoder_start_token_id = self.processor.tokenizer.convert_tokens_to_ids(
                "<|startoftranscript|>"
            )

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


@dataclass
class DataCollatorCTCWithPadding:
    """Pads wav2vec2 waveforms and CTC label ids separately (04_PIPELINE.md §4)."""

    processor: Any

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_values": f["input_values"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        batch["labels"] = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        return batch
