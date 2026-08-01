"""Whisper loading and LoRA / AdaLoRA wiring (02_MODELS.md §1, §3, §4)."""

from typing import Any

from pdsr.config import AdaptationSection
from pdsr.models.registry import ModelSpec
from pdsr.utils.logging import get_logger

logger = get_logger(__name__)


def load_whisper(spec: ModelSpec, language: str, task: str) -> tuple[Any, Any]:
    """Load a Whisper checkpoint plus its processor with forced language/task.

    Args:
        spec: Registry entry (family must be ``whisper``).
        language: e.g. ``en`` - forced at generation time.
        task: e.g. ``transcribe``.

    Returns:
        ``(model, processor)``.
    """
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if spec.family != "whisper":
        raise ValueError(f"{spec.key} is not a whisper model")
    processor = WhisperProcessor.from_pretrained(spec.hf_id, language=language, task=task)
    model = WhisperForConditionalGeneration.from_pretrained(spec.hf_id)
    # Force <|en|><|transcribe|> at generation; never rely on language detection
    # (03_EXPERIMENTS.md §6 lists silent language-detection as a failure mode).
    model.generation_config.language = language
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    return model, processor


def apply_lora(model: Any, adaptation: AdaptationSection) -> Any:
    """Wrap a Whisper model with the LoRA config from 02_MODELS.md §3.

    Deviation from the doc snippet: ``task_type`` is deliberately omitted.
    peft's Seq2Seq wrapper assumes text ``input_ids`` and crashes on Whisper's
    ``input_features``; the generic wrapper passes them through. Which weights
    are adapted is unchanged.
    """
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=adaptation.r,
        lora_alpha=adaptation.lora_alpha,
        lora_dropout=adaptation.lora_dropout,
        bias="none",
        target_modules=list(adaptation.target_modules),
    )
    peft_model = get_peft_model(model, cfg)
    _log_trainable(peft_model)
    return peft_model


def apply_adalora(model: Any, adaptation: AdaptationSection, total_steps: int) -> Any:
    """Wrap a Whisper model with the AdaLoRA config from 02_MODELS.md §4.

    Args:
        total_steps: Total optimizer steps for the run. Mandatory - leaving
            AdaLoRA's ``total_step`` unset silently disables the budget
            schedule (02_MODELS.md §4).
    """
    from peft import AdaLoraConfig, get_peft_model

    if total_steps <= adaptation.tinit + adaptation.tfinal:
        # peft raises a generic error for this; fail with an actionable one.
        raise ValueError(
            f"AdaLoRA needs total_steps > tinit + tfinal "
            f"({adaptation.tinit} + {adaptation.tfinal} = "
            f"{adaptation.tinit + adaptation.tfinal}), got {total_steps} - "
            "increase epochs / training data or lower tinit/tfinal"
        )
    # task_type omitted for the same input_features reason as apply_lora.
    cfg = AdaLoraConfig(
        init_r=adaptation.init_r,
        target_r=adaptation.target_r,
        beta1=adaptation.beta1,
        beta2=adaptation.beta2,
        tinit=adaptation.tinit,
        tfinal=adaptation.tfinal,
        deltaT=adaptation.delta_t,
        lora_alpha=adaptation.lora_alpha,
        lora_dropout=adaptation.lora_dropout,
        target_modules=list(adaptation.target_modules),
        total_step=total_steps,
    )
    peft_model = get_peft_model(model, cfg)

    # Without task_type, generic PeftModel.forward routes around AdaLoraModel
    # .forward - the only place peft adds AdaLoRA's orthogonal regularization
    # to the loss. Route training forwards through the tuner so the Zhang 2023
    # objective is actually optimized (verified: base_model loss includes the
    # orth-reg term, wrapper loss does not).
    import types

    def _forward_via_tuner(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)

    peft_model.forward = types.MethodType(_forward_via_tuner, peft_model)

    _log_trainable(peft_model)
    return peft_model


def count_trainable(model: Any) -> tuple[int, int, float]:
    """Return (trainable_params, total_params, trainable_pct)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total, 100.0 * trainable / total


def _log_trainable(model: Any) -> None:
    trainable, total, pct = count_trainable(model)
    logger.info("trainable params: %s / %s (%.2f%%)", f"{trainable:,}", f"{total:,}", pct)
