"""Shared fixtures: synthetic WAV generation for data-layer tests."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def make_wav(
    path: Path,
    duration_s: float = 1.0,
    sr: int = 16_000,
    channels: int = 1,
    freq: float = 440.0,
    leading_silence_s: float = 0.0,
    trailing_silence_s: float = 0.0,
) -> Path:
    """Write a synthetic sine-tone WAV with optional silence padding."""
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    tone = 0.5 * np.sin(2 * np.pi * freq * t).astype(np.float32)
    lead = np.zeros(int(sr * leading_silence_s), dtype=np.float32)
    trail = np.zeros(int(sr * trailing_silence_s), dtype=np.float32)
    signal = np.concatenate([lead, tone, trail])
    if channels == 2:
        signal = np.stack([signal, signal], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, signal, sr, subtype="PCM_16")
    return path


@pytest.fixture
def wav_factory():
    return make_wav
