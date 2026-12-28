"""Training-time waveform and spectrogram augmentations."""

from __future__ import annotations

import numpy as np


def add_gaussian_noise(
    y: np.ndarray,
    snr_db_range: tuple[float, float] = (15.0, 30.0),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add white Gaussian noise at a randomly sampled SNR (in dB)."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.size == 0:
        return arr

    signal_power = float(np.mean(arr**2))
    if signal_power <= 1e-10:
        return arr

    gen = rng if rng is not None else np.random.default_rng()
    snr_db = float(gen.uniform(snr_db_range[0], snr_db_range[1]))
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = gen.normal(0.0, np.sqrt(noise_power), size=arr.shape).astype(np.float32)
    return np.clip(arr + noise, -1.0, 1.0).astype(np.float32)


def random_time_shift(
    y: np.ndarray,
    max_shift_frac: float = 0.12,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Shift a 1D waveform left or right by up to max_shift_frac, zero-padding edges."""
    arr = np.asarray(y, dtype=np.float32)
    n = arr.shape[0]
    if n == 0 or max_shift_frac <= 0.0:
        return arr

    gen = rng if rng is not None else np.random.default_rng()
    max_shift = int(n * max_shift_frac)
    if max_shift == 0:
        return arr

    shift = int(gen.integers(-max_shift, max_shift + 1))
    if shift == 0:
        return arr

    out = np.zeros_like(arr, dtype=np.float32)
    if shift > 0:
        out[shift:] = arr[:-shift]
    else:
        out[:shift] = arr[-shift:]
    return out


def random_gain(
    y: np.ndarray,
    gain_range: tuple[float, float] = (0.75, 1.25),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Scale waveform amplitude randomly within gain_range."""
    arr = np.asarray(y, dtype=np.float32)
    gen = rng if rng is not None else np.random.default_rng()
    gain = float(gen.uniform(gain_range[0], gain_range[1]))
    return np.clip(arr * gain, -1.0, 1.0).astype(np.float32)


def augment_waveform(
    y: np.ndarray,
    noise_prob: float = 0.5,
    shift_prob: float = 0.5,
    gain_prob: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply stochastic waveform augmentations for training."""
    gen = rng if rng is not None else np.random.default_rng()
    out = np.asarray(y, dtype=np.float32)

    if gen.random() < shift_prob:
        out = random_time_shift(out, rng=gen)
    if gen.random() < gain_prob:
        out = random_gain(out, rng=gen)
    if gen.random() < noise_prob:
        out = add_gaussian_noise(out, rng=gen)
    return out


def spec_augment(
    spec: np.ndarray,
    freq_mask_param: int = 16,
    time_mask_param: int = 15,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
    fill_value: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply SpecAugment frequency and time masks to a 2D (n_mels, time_frames) spectrogram."""
    if spec.ndim != 2:
        raise ValueError(f"Expected 2D spectrogram, got shape {spec.shape}")

    gen = rng if rng is not None else np.random.default_rng()
    out = np.array(spec, dtype=np.float32, copy=True)
    n_mels, n_frames = out.shape

    max_f = min(freq_mask_param, n_mels)
    for _ in range(num_freq_masks):
        if max_f <= 0:
            break
        width = int(gen.integers(0, max_f + 1))
        if width > 0:
            f0 = int(gen.integers(0, n_mels - width + 1))
            out[f0 : f0 + width, :] = fill_value

    max_t = min(time_mask_param, n_frames)
    for _ in range(num_time_masks):
        if max_t <= 0:
            break
        width = int(gen.integers(0, max_t + 1))
        if width > 0:
            t0 = int(gen.integers(0, n_frames - width + 1))
            out[:, t0 : t0 + width] = fill_value

    return out
