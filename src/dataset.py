"""Dataset parsing, metadata generation, and speaker-independent splitting."""

from __future__ import annotations

import csv
import wave
from pathlib import Path
from typing import Any

RAVDESS_MODALITIES: dict[str, str] = {
    "01": "full-av",
    "02": "video-only",
    "03": "audio-only",
}

RAVDESS_CHANNELS: dict[str, str] = {
    "01": "speech",
    "02": "song",
}

RAVDESS_EMOTIONS: dict[str, str] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

RAVDESS_INTENSITIES: dict[str, str] = {
    "01": "normal",
    "02": "strong",
}

RAVDESS_STATEMENTS: dict[str, str] = {
    "01": "Kids are talking by the door",
    "02": "Dogs are sitting by the door",
}

DEFAULT_VAL_ACTORS: tuple[int, ...] = (19, 20, 21)
DEFAULT_TEST_ACTORS: tuple[int, ...] = (22, 23, 24)

METADATA_COLUMNS: list[str] = [
    "filepath",
    "filename",
    "dataset",
    "modality",
    "vocal_channel",
    "emotion",
    "intensity",
    "statement",
    "repetition",
    "actor_id",
    "gender",
    "duration_sec",
    "split",
]


def parse_ravdess_filename(path: str | Path) -> dict[str, Any]:
    """Parse a RAVDESS audio filename into structured metadata fields.

    Expected stem format: ``MM-VC-EM-IN-ST-RP-AC`` (7 two-digit codes).
    """
    file_path = Path(path)
    parts = file_path.stem.split("-")
    if len(parts) != 7:
        raise ValueError(
            f"Invalid RAVDESS filename '{file_path.name}': expected 7 '-' separated codes."
        )

    mod_code, ch_code, emo_code, int_code, stmt_code, rep_code, actor_code = parts

    if mod_code not in RAVDESS_MODALITIES:
        raise ValueError(f"Unknown modality code '{mod_code}' in '{file_path.name}'.")
    if ch_code not in RAVDESS_CHANNELS:
        raise ValueError(f"Unknown vocal channel code '{ch_code}' in '{file_path.name}'.")
    if emo_code not in RAVDESS_EMOTIONS:
        raise ValueError(f"Unknown emotion code '{emo_code}' in '{file_path.name}'.")
    if int_code not in RAVDESS_INTENSITIES:
        raise ValueError(f"Unknown intensity code '{int_code}' in '{file_path.name}'.")
    if stmt_code not in RAVDESS_STATEMENTS:
        raise ValueError(f"Unknown statement code '{stmt_code}' in '{file_path.name}'.")

    try:
        repetition = int(rep_code)
        actor_id = int(actor_code)
    except ValueError as exc:
        raise ValueError(
            f"Non-numeric repetition or actor code in '{file_path.name}'."
        ) from exc

    gender = "male" if actor_id % 2 == 1 else "female"

    return {
        "filepath": str(file_path.resolve()),
        "filename": file_path.name,
        "dataset": "ravdess",
        "modality": RAVDESS_MODALITIES[mod_code],
        "vocal_channel": RAVDESS_CHANNELS[ch_code],
        "emotion": RAVDESS_EMOTIONS[emo_code],
        "intensity": RAVDESS_INTENSITIES[int_code],
        "statement": RAVDESS_STATEMENTS[stmt_code],
        "repetition": repetition,
        "actor_id": actor_id,
        "gender": gender,
    }


def get_audio_duration(path: str | Path) -> float | None:
    """Return audio duration in seconds from WAV header, or None if unreadable."""
    file_path = Path(path)
    try:
        with wave.open(str(file_path), "rb") as wav_file:
            rate = wav_file.getframerate()
            if rate > 0:
                return round(wav_file.getnframes() / float(rate), 4)
    except (wave.Error, OSError, EOFError):
        pass

    try:
        import soundfile as sf  # type: ignore import-not-found

        info = sf.info(str(file_path))
        return round(float(info.duration), 4)
    except Exception:
        return None


def assign_speaker_split(
    actor_id: int,
    val_actors: tuple[int, ...] = DEFAULT_VAL_ACTORS,
    test_actors: tuple[int, ...] = DEFAULT_TEST_ACTORS,
) -> str:
    """Assign 'train', 'val', or 'test' strictly by actor_id to prevent data leakage."""
    overlap = set(val_actors) & set(test_actors)
    if overlap:
        raise ValueError(f"val_actors and test_actors overlap on: {sorted(overlap)}")

    if actor_id in test_actors:
        return "test"
    if actor_id in val_actors:
        return "val"
    return "train"


def build_ravdess_records(
    root_dir: str | Path,
    vocal_channel: str | None = "speech",
    include_duration: bool = True,
    val_actors: tuple[int, ...] = DEFAULT_VAL_ACTORS,
    test_actors: tuple[int, ...] = DEFAULT_TEST_ACTORS,
) -> list[dict[str, Any]]:
    """Scan ``root_dir`` for RAVDESS .wav files and build deduplicated metadata records.

    Kaggle's RAVDESS archive often contains both ``Actor_XX/*.wav`` and a nested
    ``audio_speech_actors_01-24/Actor_XX/*.wav`` copy. Deduplicating by filename
    (preferring the shallowest path) prevents duplicate samples across splits.
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    wav_paths = sorted(
        root.rglob("*.wav"),
        key=lambda p: (len(p.relative_to(root).parts), str(p)),
    )

    seen_filenames: set[str] = set()
    records: list[dict[str, Any]] = []

    for wav_path in wav_paths:
        if wav_path.name in seen_filenames:
            continue
        seen_filenames.add(wav_path.name)

        meta = parse_ravdess_filename(wav_path)
        if vocal_channel is not None and meta["vocal_channel"] != vocal_channel:
            continue

        meta["duration_sec"] = get_audio_duration(wav_path) if include_duration else None
        meta["split"] = assign_speaker_split(
            meta["actor_id"],
            val_actors=val_actors,
            test_actors=test_actors,
        )
        records.append(meta)

    records.sort(key=lambda r: (r["actor_id"], r["emotion"], r["filename"]))
    return records


def save_metadata_csv(records: list[dict[str, Any]], output_csv: str | Path) -> Path:
    """Write metadata records to a CSV file and return the output path."""
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    return out_path


def build_ravdess_dataframe(
    root_dir: str | Path,
    output_csv: str | Path | None = None,
    vocal_channel: str | None = "speech",
    include_duration: bool = True,
    val_actors: tuple[int, ...] = DEFAULT_VAL_ACTORS,
    test_actors: tuple[int, ...] = DEFAULT_TEST_ACTORS,
):
    """Build RAVDESS metadata as a pandas DataFrame (optionally saving to CSV)."""
    import pandas as pd

    records = build_ravdess_records(
        root_dir=root_dir,
        vocal_channel=vocal_channel,
        include_duration=include_duration,
        val_actors=val_actors,
        test_actors=test_actors,
    )
    if output_csv is not None:
        save_metadata_csv(records, output_csv)

    return pd.DataFrame(records, columns=METADATA_COLUMNS)
