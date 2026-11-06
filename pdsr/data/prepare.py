"""Raw WAVs -> processed splits + manifests (01_DATA.md, 04_PIPELINE.md §2).

The raw directory is strictly read-only: this module never writes, renames,
or deletes anything under it (06_CONSTRAINTS.md §2).
"""

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from pdsr.data.splits import SplitItem, assign_splits, compute_split_hashes
from pdsr.utils.io import sha1_file, write_json, write_jsonl
from pdsr.utils.logging import get_logger

logger = get_logger(__name__)

# Canonical semantic categories (01_DATA.md §3). A directory outside this
# enum is a hard error - never silently invent categories.
CATEGORIES: tuple[str, ...] = (
    "actions_or_verbs",
    "basic_needs",
    "descriptors",
    "directions_and_locations",
    "greetings_and_social",
    "numbers",
    "questions_and_connectors",
    "technology_and_devices",
    "time",
)
# The sentence corpus uses the sentence length as its category (EXTENSION_PLAN.md, Phase 16).
SENTENCE_CATEGORIES: tuple[str, ...] = ("two_words", "three_words", "four_words", "five_words")
KNOWN_CATEGORIES: tuple[str, ...] = CATEGORIES + SENTENCE_CATEGORIES

TARGET_SR = 16_000
TRIM_TOP_DB = 40  # silence threshold relative to peak (01_DATA.md §8)
TRIM_PAD_S = 0.2  # pad left after trimming, per side

_TAKE_SUFFIX = re.compile(r"_\d+$")
_VALID_TEXT = re.compile(r"^[a-z]+(?: [a-z]+)*$")


@dataclass(frozen=True)
class RawRecording:
    """One discovered raw WAV plus its filename-derived metadata."""

    path: Path
    session: int
    category: str
    text_raw: str  # original filename stem
    text: str  # normalized transcript


def stem_to_text(stem: str) -> str:
    """Filename stem -> normalized transcript.

    Trims whitespace, strips one trailing take suffix (``_01``), lowercases,
    and maps underscores to spaces (future multi-word utterances).

    Raises:
        ValueError: If the result is not lowercase words - a malformed
            filename must fail loudly, not train on a garbage transcript.
    """
    text = _TAKE_SUFFIX.sub("", stem.strip()).lower().replace("_", " ").strip()
    if not _VALID_TEXT.match(text):
        raise ValueError(f"cannot derive a transcript from filename stem {stem!r}")
    return text


def _resolve_raw_root(raw: Path) -> Path:
    """Return the directory that contains the session digit dirs.

    Accepts both ``audios/`` itself and a parent like ``data/raw/`` that
    holds a single ``audios/`` folder (01_DATA.md §4).
    """
    if any(p.is_dir() and p.name.isdigit() for p in raw.iterdir()):
        return raw
    nested = raw / "audios"
    if nested.is_dir() and any(p.is_dir() and p.name.isdigit() for p in nested.iterdir()):
        logger.info("no session dirs directly under %s; using %s", raw, nested)
        return nested
    raise FileNotFoundError(
        f"no session directories (named '1', '2', ...) found under {raw} - "
        "point --raw at the folder that contains them"
    )


def discover(raw: Path) -> list[RawRecording]:
    """Walk the raw tree and return every recording with parsed metadata.

    Raises:
        FileNotFoundError: If the raw layout is not recognizable.
        ValueError: On a category directory outside the canonical enum, or a
            filename that cannot yield a transcript.
    """
    root = _resolve_raw_root(raw)
    recordings: list[RawRecording] = []
    for session_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        session = int(session_dir.name)
        for category_dir in sorted(p for p in session_dir.iterdir() if p.is_dir()):
            if category_dir.name not in KNOWN_CATEGORIES:
                raise ValueError(
                    f"unknown category directory {category_dir.name!r} in session "
                    f"{session} - canonical categories are listed in 01_DATA.md §3; "
                    "rename the folder or update the enum after discussing it"
                )
            # suffix.lower() instead of glob: glob is case-insensitive on
            # Windows but case-sensitive on Linux, which would silently give
            # the two platforms different corpora and different splits.
            wavs = sorted(
                p for p in category_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"
            )
            for wav in wavs:
                stem = wav.stem
                recordings.append(
                    RawRecording(
                        path=wav,
                        session=session,
                        category=category_dir.name,
                        text_raw=stem,
                        text=stem_to_text(stem),
                    )
                )
    if not recordings:
        raise FileNotFoundError(f"no .wav files found under {root}")
    _log_counts(recordings)
    return recordings


def _log_counts(recordings: list[RawRecording]) -> None:
    sessions = sorted({r.session for r in recordings})
    for session in sessions:
        per_cat = {
            cat: sum(1 for r in recordings if r.session == session and r.category == cat)
            for cat in KNOWN_CATEGORIES
        }
        total = sum(per_cat.values())
        logger.info(
            "session %d: %d files | %s",
            session,
            total,
            ", ".join(f"{c}={n}" for c, n in per_cat.items() if n),
        )
    words = {r.text for r in recordings}
    logger.info(
        "discovered %d files, %d unique words, %d sessions",
        len(recordings),
        len(words),
        len(sessions),
    )


@dataclass
class ProcessedAudio:
    """Result of resample + trim for one recording."""

    samples: np.ndarray
    duration_pretrim_s: float
    duration_s: float
    resampled_from: int | None  # original sample rate if it was not 16 kHz
    downmixed: bool


def process_audio(path: Path) -> ProcessedAudio:
    """Load a WAV, convert to 16 kHz mono, and trim leading/trailing silence.

    Only silence *outside* the voiced region is touched; pauses and voiced
    disfluencies inside the utterance are part of the target signal and are
    preserved (01_DATA.md §8, 06 project context).
    """
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    downmixed = samples.shape[1] > 1
    mono = samples.mean(axis=1) if downmixed else samples[:, 0]

    resampled_from: int | None = None
    if sr != TARGET_SR:
        if sr < TARGET_SR:
            # Upsampling adds no information but keeps the corpus uniform.
            logger.warning("%s is %d Hz (< 16 kHz target); quality may suffer", path, sr)
        mono = librosa.resample(mono, orig_sr=sr, target_sr=TARGET_SR, res_type="soxr_hq")
        resampled_from = sr

    duration_pretrim = len(mono) / TARGET_SR
    # Silence must be detected on absolute level: librosa.effects.trim
    # measures dB relative to the file's own peak, so an all-silent file
    # never reports an empty voiced interval.
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak < 1e-4:  # ~-80 dBFS: effectively silent or corrupt
        logger.warning("%s appears fully silent; keeping it untrimmed - check the recording", path)
        trimmed = mono
    else:
        # frame/hop tightened for 16 kHz: default 2048/512 quantizes the
        # boundary by up to 128 ms, blurring the exact 200 ms pad of the spec
        _, (start, end) = librosa.effects.trim(
            mono, top_db=TRIM_TOP_DB, frame_length=512, hop_length=128
        )
        pad = int(TRIM_PAD_S * TARGET_SR)
        trimmed = mono[max(0, start - pad) : min(len(mono), end + pad)]
    return ProcessedAudio(
        samples=trimmed,
        duration_pretrim_s=round(duration_pretrim, 3),
        duration_s=round(len(trimmed) / TARGET_SR, 3),
        resampled_from=resampled_from,
        downmixed=downmixed,
    )


def prepare(raw: Path, out: Path, force: bool = False) -> dict:
    """Run the full prepare step: discover, process, split, write manifests.

    Args:
        raw: Directory holding session folders (read-only).
        out: Output directory, e.g. ``data/processed``.
        force: Overwrite an existing non-empty output directory.

    Returns:
        The split-hash summary dict (also written to ``split_hashes.json``).
    """
    raw = raw.resolve()
    out = out.resolve()
    if out == raw or raw in out.parents or out in raw.parents:
        raise ValueError(f"output dir {out} must not overlap the raw dir {raw}")

    if out.exists() and any(out.iterdir()):
        if not force:
            raise FileExistsError(f"{out} already exists - pass --force to overwrite")
        logger.info("--force: removing existing %s", out)
        shutil.rmtree(out)

    recordings = discover(raw)

    items = [SplitItem(r.session, r.category, r.path.name) for r in recordings]
    assignment = assign_splits(items)
    hashes = compute_split_hashes(assignment)

    manifests: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    resample_report: list[dict] = []
    seen_names: dict[str, Path] = {}

    for rec in recordings:
        split = assignment[SplitItem(rec.session, rec.category, rec.path.name).key]
        processed = process_audio(rec.path)

        out_name = f"{rec.text.replace(' ', '_')}_s{rec.session:02d}.wav"
        if out_name in seen_names:
            raise ValueError(
                f"output name collision: {rec.path} and {seen_names[out_name]} both "
                f"map to {out_name}"
            )
        seen_names[out_name] = rec.path

        audio_dir = out / split / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        out_path = audio_dir / out_name
        sf.write(out_path, processed.samples, TARGET_SR, subtype="PCM_16")

        if processed.resampled_from is not None or processed.downmixed:
            # 01_DATA.md §2 requires a warning naming each offending file.
            logger.warning(
                "converted %s (%s%s)",
                rec.path,
                f"{processed.resampled_from} Hz -> 16000 Hz" if processed.resampled_from else "",
                "; stereo -> mono" if processed.downmixed else "",
            )
            resample_report.append(
                {
                    "raw_path": str(rec.path),
                    "original_sr": processed.resampled_from or TARGET_SR,
                    "downmixed": processed.downmixed,
                }
            )

        manifests[split].append(
            {
                "audio_path": f"audio/{out_name}",
                "text": rec.text,
                "text_raw": rec.text_raw,
                "category": rec.category,
                "session": rec.session,
                "duration_s": processed.duration_s,
                "duration_pretrim_s": processed.duration_pretrim_s,
                "sha1": sha1_file(out_path),
            }
        )

    for split, rows in manifests.items():
        rows.sort(key=lambda r: r["audio_path"])
        write_jsonl(out / split / "manifest.jsonl", rows)
        total_s = sum(r["duration_s"] for r in rows)
        logger.info("%s: %d files, %.1f min", split, len(rows), total_s / 60)

    write_json(out / "split_hashes.json", hashes)
    if resample_report:
        write_json(out / "resample_report.json", {"converted": resample_report})
        logger.warning(
            "%d of %d files needed sample-rate/channel conversion - full list in %s",
            len(resample_report),
            len(recordings),
            out / "resample_report.json",
        )
    return hashes
