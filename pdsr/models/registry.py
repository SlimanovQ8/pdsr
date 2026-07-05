"""Model key -> Hugging Face ID mapping (02_MODELS.md §6).

Single source of truth. Add new keys explicitly; never silently swap a
default checkpoint.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    family: Literal["whisper", "wav2vec2"]


_REGISTRY: dict[str, ModelSpec] = {
    "whisper-medium": ModelSpec(
        key="whisper-medium",
        hf_id="openai/whisper-medium",
        family="whisper",
    ),
    "wav2vec2-large": ModelSpec(
        key="wav2vec2-large",
        hf_id="facebook/wav2vec2-large-960h",
        family="wav2vec2",
    ),
}


def resolve(key: str) -> ModelSpec:
    """Look up a model key.

    Raises:
        KeyError: With the list of known keys, if the key is not registered.
    """
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(f"unknown model key {key!r}; registered keys: {sorted(_REGISTRY)}") from None
