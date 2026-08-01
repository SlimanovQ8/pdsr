"""Regression tests for defects found in the adversarial review.

Each test pins one confirmed finding so it cannot reappear.
"""

import logging as pylogging
from pathlib import Path

import numpy as np
import pytest

from pdsr.utils.logging import add_file_handler


def test_file_handler_replaced_not_accumulated(tmp_path: Path) -> None:
    """Multi-run sessions must not cross-contaminate train.log files."""
    add_file_handler(tmp_path / "run1" / "train.log")
    add_file_handler(tmp_path / "run2" / "train.log")
    root = pylogging.getLogger("pdsr")
    file_handlers = [h for h in root.handlers if isinstance(h, pylogging.FileHandler)]
    assert len(file_handlers) == 1
    assert Path(file_handlers[0].baseFilename).parent.name == "run2"


def test_run_config_paths_are_posix() -> None:
    """Run configs written on Windows must stay loadable on Linux."""
    from pdsr.config import RunConfig, dump_resolved_config

    cfg = RunConfig.model_validate(
        {
            "run_id": "x",
            "model": {"key": "whisper-medium", "language": "en", "task": "transcribe"},
            "adaptation": {"type": "none"},
            "data": {"processed_dir": "data\\processed"},
        }
    )
    dumped = dump_resolved_config(cfg)
    assert "\\" not in dumped["data"]["processed_dir"]


def test_adalora_schedule_guard() -> None:
    """total_steps <= tinit + tfinal must fail with an actionable message."""
    from pdsr.config import AdaptationSection
    from pdsr.models.whisper_peft import apply_adalora

    adaptation = AdaptationSection(type="adalora", init_r=4, target_r=2, tinit=200, tfinal=1000)
    with pytest.raises(ValueError, match="tinit"):
        apply_adalora(model=None, adaptation=adaptation, total_steps=1100)


@pytest.mark.slow
class TestSemanticGuard:
    def test_punctuation_only_hypothesis_scores_zero(self) -> None:
        from pdsr.metrics.semantic import semantic_score

        assert semantic_score(["laptop"], ["..."]) == pytest.approx(0.0)
        assert semantic_score(["laptop"], ["?!"]) == pytest.approx(0.0)


@pytest.mark.slow
class TestWhisperCollatorSot:
    def test_leading_sot_stripped_from_labels(self) -> None:
        """Labels must NOT start with <|startoftranscript|> after collation,
        or shift_tokens_right trains the decoder on a double-SOT prompt."""
        from transformers import WhisperProcessor

        from pdsr.data.dataset import DataCollatorSpeechSeq2SeqWithPadding

        processor = WhisperProcessor.from_pretrained(
            "openai/whisper-tiny", language="en", task="transcribe"
        )
        sot = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        label_ids = processor.tokenizer("hello world").input_ids
        assert label_ids[0] == sot  # tokenizer does prepend SOT

        collator = DataCollatorSpeechSeq2SeqWithPadding(processor, sot)
        features = [{"input_features": np.zeros((80, 3000), dtype=np.float32), "labels": label_ids}]
        batch = collator(features)
        assert batch["labels"][0, 0].item() != sot
        # language token is now first - matching the forced generation prefix
        lang = processor.tokenizer.convert_tokens_to_ids("<|en|>")
        assert batch["labels"][0, 0].item() == lang


@pytest.mark.slow
class TestCtcMetricsPadding:
    def test_eval_loop_padding_not_decoded_as_unk(self) -> None:
        """-100 cross-batch padding in predictions must decode to nothing."""
        from transformers import Wav2Vec2Processor

        from pdsr.train import _make_ctc_compute_metrics

        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h")
        compute_metrics = _make_ctc_compute_metrics(processor)

        # no adjacent repeated letters: CTC decoding collapses those
        ids = processor.tokenizer("WORLD").input_ids

        class Pred:
            predictions = np.array([[*ids, -100, -100, -100]])
            label_ids = np.array([[*ids, -100, -100, -100]])

        metrics = compute_metrics(Pred())
        assert metrics["wer"] == 0.0  # identical text; padding adds no "unk" word
