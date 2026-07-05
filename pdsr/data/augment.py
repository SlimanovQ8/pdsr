"""Optional training-time augmentation (01_DATA.md §9).

Only active when a config sets ``data.augment: true``, and only ever applied
to the train split — never during evaluation.
"""

import numpy as np


def build_augmenter():
    """Return the audiomentations pipeline defined in 01_DATA.md §9."""
    from audiomentations import (
        AddGaussianNoise,
        Compose,
        PitchShift,
        RoomSimulator,
        TimeStretch,
    )

    return Compose(
        [
            AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.3),
            TimeStretch(min_rate=0.9, max_rate=1.1, p=0.3, leave_length_unchanged=False),
            PitchShift(min_semitones=-2, max_semitones=2, p=0.2),
            RoomSimulator(p=0.2),
        ]
    )


def apply_augmentation(augmenter, samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply the pipeline to one waveform."""
    return augmenter(samples=samples, sample_rate=sample_rate)
