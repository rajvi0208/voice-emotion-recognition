"""Unit tests for core audio preprocessing helpers."""

from __future__ import annotations

import unittest

import numpy as np

from src.preprocess import DEFAULT_TARGET_SAMPLES, fix_audio_length, normalize_waveform


class TestPreprocessHelpers(unittest.TestCase):
    def test_fix_audio_length_pads_short_signal_centered(self) -> None:
        y = np.array([1.0, 2.0], dtype=np.float32)
        out = fix_audio_length(y, target_length=6, pad_mode="center")
        np.testing.assert_allclose(out, np.array([0.0, 0.0, 1.0, 2.0, 0.0, 0.0], dtype=np.float32))

    def test_fix_audio_length_crops_long_signal_centered(self) -> None:
        y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        out = fix_audio_length(y, target_length=4, pad_mode="center")
        np.testing.assert_allclose(out, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    def test_fix_audio_length_right_mode_and_exact_length(self) -> None:
        y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        padded = fix_audio_length(y, target_length=5, pad_mode="right")
        np.testing.assert_allclose(padded, np.array([1.0, 2.0, 3.0, 0.0, 0.0], dtype=np.float32))

        exact = fix_audio_length(y, target_length=3)
        np.testing.assert_allclose(exact, y)

    def test_fix_audio_length_invalid_args(self) -> None:
        y = np.ones(10, dtype=np.float32)
        with self.assertRaises(ValueError):
            fix_audio_length(y, target_length=0)
        with self.assertRaises(ValueError):
            fix_audio_length(y, target_length=5, pad_mode="left")

    def test_normalize_waveform_scales_and_handles_silence(self) -> None:
        y = np.array([-0.5, 0.25, 0.0], dtype=np.float32)
        norm = normalize_waveform(y)
        self.assertAlmostEqual(float(np.max(np.abs(norm))), 1.0, places=6)
        np.testing.assert_allclose(norm, np.array([-1.0, 0.5, 0.0], dtype=np.float32))

        silent = np.zeros(100, dtype=np.float32)
        norm_silent = normalize_waveform(silent)
        np.testing.assert_allclose(norm_silent, silent)
        self.assertFalse(np.isnan(norm_silent).any())

        empty = np.array([], dtype=np.float32)
        self.assertEqual(normalize_waveform(empty).size, 0)

    def test_default_target_samples_is_three_seconds_at_16khz(self) -> None:
        self.assertEqual(DEFAULT_TARGET_SAMPLES, 48000)


if __name__ == "__main__":
    unittest.main()
