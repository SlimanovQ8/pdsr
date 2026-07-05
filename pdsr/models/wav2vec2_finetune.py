"""wav2vec 2.0 loading and top-n fine-tune wiring (02_MODELS.md §2, §5).

No LoRA here by design: the comparison point is a conventional partial
fine-tune (top-n Transformer layers + CTC head), per Baskar 2022.
"""

from typing import Any

from pdsr.models.registry import ModelSpec
from pdsr.models.whisper_peft import count_trainable
from pdsr.utils.logging import get_logger

logger = get_logger(__name__)


def load_wav2vec2(spec: ModelSpec) -> tuple[Any, Any]:
    """Load a wav2vec2 CTC checkpoint plus its processor.

    ``ctc_zero_infinity=True`` guards against infinite CTC loss on very short
    inputs (single words). ``ctc_loss_reduction="mean"`` is the standard HF
    CTC fine-tuning setting; the 960h checkpoint's config predates the key,
    whose library default ("sum") makes gradients scale with batch text
    length and trip clipping every step.
    """
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    if spec.family != "wav2vec2":
        raise ValueError(f"{spec.key} is not a wav2vec2 model")
    processor = Wav2Vec2Processor.from_pretrained(spec.hf_id)
    model = Wav2Vec2ForCTC.from_pretrained(
        spec.hf_id, ctc_loss_reduction="mean", ctc_zero_infinity=True
    )
    return model, processor


def apply_top_n_finetune(model: Any, top_n: int) -> Any:
    """Freeze everything except the top ``top_n`` Transformer layers + CTC head.

    Recipe from 02_MODELS.md §5: conv feature encoder frozen, bottom
    Transformer layers frozen, top-n layers and ``lm_head`` trainable
    (~15 % of parameters for top_n=4 on wav2vec2-large).
    """
    layers = model.wav2vec2.encoder.layers
    if not 0 < top_n <= len(layers):
        raise ValueError(f"top_n must be in 1..{len(layers)}, got {top_n}")

    for param in model.parameters():
        param.requires_grad = False
    for layer in layers[-top_n:]:
        for param in layer.parameters():
            param.requires_grad = True
    for param in model.lm_head.parameters():
        param.requires_grad = True

    # freeze_feature_encoder also disables its gradient checkpoint hooks
    model.freeze_feature_encoder()

    trainable, total, pct = count_trainable(model)
    logger.info(
        "top-%d fine-tune: trainable params %s / %s (%.2f%%)",
        top_n,
        f"{trainable:,}",
        f"{total:,}",
        pct,
    )
    return model
