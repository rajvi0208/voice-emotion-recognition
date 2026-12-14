"""Unit tests for RAVDESS dataset parsing and speaker-independent splitting."""

from __future__ import annotations

import csv
import struct
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from src.dataset import (
    assign_speaker_split,
    build_ravdess_records,
    parse_ravdess_filename,
    save_metadata_csv,
)


def _write_silent_wav(path: Path, duration_sec: float = 0.5, sample_rate: int = 16000) -> None:
    """Create a valid mono 16-bit PCM WAV file for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))


class TestRavdessDataset(unittest.TestCase):
    def test_parse_ravdess_filename_valid(self) -> None:
        meta = parse_ravdess_filename("Actor_03/03-01-05-02-01-02-03.wav")
        self.assertEqual(meta["modality"], "audio-only")
        self.assertEqual(meta["vocal_channel"], "speech")
        self.assertEqual(meta["emotion"], "angry")
        self.assertEqual(meta["intensity"], "strong")
        self.assertEqual(meta["statement"], "Kids are talking by the door")
        self.assertEqual(meta["repetition"], 2)
        self.assertEqual(meta["actor_id"], 3)
        self.assertEqual(meta["gender"], "male")

        meta_female = parse_ravdess_filename("03-01-03-01-02-01-24.wav")
        self.assertEqual(meta_female["emotion"], "happy")
        self.assertEqual(meta_female["actor_id"], 24)
        self.assertEqual(meta_female["gender"], "female")

    def test_parse_ravdess_filename_invalid(self) -> None:
        with self.assertRaises(ValueError):
            parse_ravdess_filename("bad_name.wav")

        with self.assertRaises(ValueError):
            parse_ravdess_filename("03-01-99-01-01-01-01.wav")

    def test_build_records_deduplicates_and_splits_by_speaker(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Train actor 1 (speech)
            _write_silent_wav(root / "Actor_01" / "03-01-03-01-01-01-01.wav", duration_sec=0.5)
            # Duplicate nested copy like Kaggle's RAVDESS zip
            _write_silent_wav(
                root / "audio_speech_actors_01-24" / "Actor_01" / "03-01-03-01-01-01-01.wav",
                duration_sec=0.5,
            )
            # Song file (should be filtered out when vocal_channel="speech")
            _write_silent_wav(root / "Actor_01" / "03-02-03-01-01-01-01.wav", duration_sec=0.5)
            # Val actor 19
            _write_silent_wav(root / "Actor_19" / "03-01-04-01-01-01-19.wav", duration_sec=1.0)
            # Test actor 22
            _write_silent_wav(root / "Actor_22" / "03-01-05-02-02-01-22.wav", duration_sec=0.75)

            records = build_ravdess_records(root)
            self.assertEqual(len(records), 3)

            by_actor = {r["actor_id"]: r for r in records}
            self.assertEqual(by_actor[1]["split"], "train")
            self.assertAlmostEqual(by_actor[1]["duration_sec"], 0.5, places=3)
            self.assertEqual(by_actor[19]["split"], "val")
            self.assertAlmostEqual(by_actor[19]["duration_sec"], 1.0, places=3)
            self.assertEqual(by_actor[22]["split"], "test")
            self.assertAlmostEqual(by_actor[22]["duration_sec"], 0.75, places=3)

            # Verify zero speaker overlap across splits
            train_actors = {r["actor_id"] for r in records if r["split"] == "train"}
            val_actors = {r["actor_id"] for r in records if r["split"] == "val"}
            test_actors = {r["actor_id"] for r in records if r["split"] == "test"}
            self.assertFalse(train_actors & val_actors)
            self.assertFalse(train_actors & test_actors)
            self.assertFalse(val_actors & test_actors)

            # Verify CSV serialization
            csv_path = save_metadata_csv(records, root / "processed" / "metadata.csv")
            with csv_path.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)

    def test_assign_speaker_split_rejects_overlap(self) -> None:
        with self.assertRaises(ValueError):
            assign_speaker_split(1, val_actors=(19, 20), test_actors=(20, 21))


if __name__ == "__main__":
    unittest.main()
