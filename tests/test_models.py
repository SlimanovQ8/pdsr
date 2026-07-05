"""Tests for pdsr.models — registry and freeze/PEFT wiring on tiny checkpoints."""

import pytest

from pdsr.models.registry import resolve


class TestRegistry:
    def test_whisper_medium(self) -> None:
        spec = resolve("whisper-medium")
        assert spec.hf_id == "openai/whisper-medium"
        assert spec.family == "whisper"

    def test_wav2vec2_large(self) -> None:
        spec = resolve("wav2vec2-large")
        assert spec.hf_id == "facebook/wav2vec2-large-960h"
        assert spec.family == "wav2vec2"

    def test_unknown_key_raises_with_choices(self) -> None:
        with pytest.raises(KeyError, match="whisper-medium"):
            resolve("whisper-large-v3")


class TestCountTrainable:
    def test_math(self) -> None:
        torch = pytest.importorskip("torch")
        from pdsr.models.whisper_peft import count_trainable

        model = torch.nn.Sequential(torch.nn.Linear(10, 10), torch.nn.Linear(10, 10))
        for p in model[1].parameters():
            p.requires_grad = False
        trainable, total, pct = count_trainable(model)
        assert total == 220
        assert trainable == 110
        assert pct == pytest.approx(50.0)


@pytest.mark.slow
class TestTinyModelWiring:
    """Wiring checks on hf-internal-testing tiny-random checkpoints (downloads)."""

    def test_lora_on_tiny_whisper(self) -> None:
        pytest.importorskip("peft")
        from transformers import WhisperForConditionalGeneration

        from pdsr.config import AdaptationSection
        from pdsr.models.whisper_peft import apply_lora, count_trainable

        model = WhisperForConditionalGeneration.from_pretrained(
            "hf-internal-testing/tiny-random-WhisperForConditionalGeneration"
        )
        peft_model = apply_lora(model, AdaptationSection(type="lora", r=2))
        _trainable, _total, pct = count_trainable(peft_model)
        assert 0 < pct < 50
        # encoder AND decoder attention must both carry adapters (02_MODELS.md §3)
        names = [n for n, _ in peft_model.named_modules() if "lora_A" in n]
        assert any(".encoder." in n for n in names)
        assert any(".decoder." in n for n in names)

    def test_adalora_on_tiny_whisper(self) -> None:
        pytest.importorskip("peft")
        from transformers import WhisperForConditionalGeneration

        from pdsr.config import AdaptationSection
        from pdsr.models.whisper_peft import apply_adalora

        model = WhisperForConditionalGeneration.from_pretrained(
            "hf-internal-testing/tiny-random-WhisperForConditionalGeneration"
        )
        adaptation = AdaptationSection(type="adalora", init_r=4, target_r=2, tinit=2, tfinal=4)
        peft_model = apply_adalora(model, adaptation, total_steps=10)
        assert peft_model.peft_config["default"].total_step == 10

    def test_top_n_freeze_on_tiny_wav2vec2(self) -> None:
        from transformers import Wav2Vec2ForCTC

        from pdsr.models.wav2vec2_finetune import apply_top_n_finetune

        model = Wav2Vec2ForCTC.from_pretrained("hf-internal-testing/tiny-random-Wav2Vec2ForCTC")
        n_layers = len(model.wav2vec2.encoder.layers)
        model = apply_top_n_finetune(model, top_n=1)
        # bottom layers frozen, top layer + head trainable
        assert all(not p.requires_grad for p in model.wav2vec2.feature_extractor.parameters())
        for i, layer in enumerate(model.wav2vec2.encoder.layers):
            expected = i >= n_layers - 1
            assert all(p.requires_grad == expected for p in layer.parameters()), i
        assert all(p.requires_grad for p in model.lm_head.parameters())

    def test_top_n_out_of_range(self) -> None:
        from transformers import Wav2Vec2ForCTC

        from pdsr.models.wav2vec2_finetune import apply_top_n_finetune

        model = Wav2Vec2ForCTC.from_pretrained("hf-internal-testing/tiny-random-Wav2Vec2ForCTC")
        with pytest.raises(ValueError):
            apply_top_n_finetune(model, top_n=999)
