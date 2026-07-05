"""Real-time factor (03_EXPERIMENTS.md §3): inference seconds per audio second."""


def rtf(inference_times_s: list[float], audio_durations_s: list[float]) -> float:
    """Mean per-sample RTF over a split. Under 1.0 is faster than real time."""
    if len(inference_times_s) != len(audio_durations_s):
        raise ValueError("time and duration lists must have equal length")
    if not inference_times_s:
        raise ValueError("no samples")
    ratios = []
    for t, d in zip(inference_times_s, audio_durations_s, strict=True):
        if d <= 0:
            raise ValueError(f"non-positive audio duration {d}")
        ratios.append(t / d)
    return sum(ratios) / len(ratios)
