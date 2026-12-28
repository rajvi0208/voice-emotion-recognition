"""Unit tests for waveform and spectrogram augmentation utilities."""

from __future__ import annotations

import unittest

import numpy as np

from src.augment import (
    add_gaussian_noise,
    augment_waveform,
    random_gain,
    random_time_shift,
    spec_augment,
)


class TestAugmentations(unittest.TestCase):
    def test_add_gaussian_noise_preserves_shape_and_bounds(self) -> None:
        rng = np.random.default_rng(0)
        y = np.sin(np.linspace(0, 8 * np.pi, 1600)).astype(np.float32) * 0.5
        noisy = add_gaussian_noise(y, snr_db_range=(20.0, 20.0), rng=rng)
        self.assertEqual(noisy.shape, y.shape)
        self.assertTrue(np.all(noisy >= -1.0) and np.all(noisy <= 1.0))
        self.assertGreater(float(np.mean(np.abs(noisy - y))), 0.0)

    def test_random_time_shift_preserves_length(self) -> None:
        rng = np.random.default_rng(1)
        y = np.arange(100, dtype=np.float32) / 100.0
        shifted = random_time_shift(y, max_shift_frac=0.2, rng=rng)
        self.assertEqual(shifted.shape, y.shape)
        self.assertEqual(shifted.dtype, np.float32)

    def test_random_gain_clips_safely(self) -> None:
        rng = np.random.default_rng(2)
        y = np.array([0.9, -0.9], dtype=np.float32)
        scaled = random_gain(y, gain_range=(1.5, 1.5), rng=rng)
        np.testing.assert_allclose(scaled, np.array([1.0, -1.0], dtype=np.float32))

    def test_augment_waveform_deterministic_with_seed(self) -> None:
        y = np.ones(400, dtype=np.float32) * 0.3
        out1 = augment_waveform(y, noise_prob=1.0, shift_prob=1.0, gain_prob=1.0, rng=np.random.default_rng(7))
        out2 = augment_waveform(y, noise_prob=1.0, shift_prob=1.0, gain_prob=1.0, rng=np.random.default_rng(7))
        np.testing.assert_allclose(out1, out2)

    def test_spec_augment_masks_without_mutating_input(self) -> None:
        spec = np.ones((64, 80), dtype=np.float32)
        masked = spec_augment(
            spec,
            freq_mask_param=10,
            time_mask_param=10,
            num_freq_masks=2,
            num_time_masks=2,
            fill_value=0.0,
            rng=np.random.default_rng(3),
        )
        self.assertEqual(masked.shape, spec.shape)
        self.assertTrue(np.all(spec == 1.0))
        self.assertTrue(np.any(masked == 0.0))

    def test_spec_augment_rejects_non_2d(self) -> None:
        with self.assertRaises(ValueError):
            spec_augment(np.ones((1, 64, 80), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
