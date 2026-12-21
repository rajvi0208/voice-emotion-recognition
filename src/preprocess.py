"""Audio preprocessing and acoustic feature extraction for Voice Emotion Recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SAMPLE_RATE: int = 16000
DEFAULT_DURATION_SEC: float = 3.0
DEFAULT_TARGET_SAMPLES: int = int(DEFAULT_SAMPLE_RATE * DEFAULT_DURATION_SEC)
DEFAULT_TOP_DB: int = 25
DEFAULT_N_MFCC: int = 40
DEFAULT_N_MELS: int = 128


def normalize_waveform(y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Peak-normalize a 1D waveform to [-1.0, 1.0] without dividing by zero."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / peak).astype(np.float32)


def fix_audio_length(
    y: np.ndarray,
    target_length: int = DEFAULT_TARGET_SAMPLES,
    pad_mode: str = "center",
) -> np.ndarray:
    """Pad or crop a 1D audio array to an exact ``target_length`` in samples."""
    if target_length <= 0:
        raise ValueError(f"target_length must be positive, got {target_length}")

    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    n_samples = arr.shape[0]

    if n_samples == target_length:
        return arr

    if n_samples > target_length:
        if pad_mode == "center":
            start = (n_samples - target_length) // 2
        elif pad_mode == "right":
            start = 0
        else:
            raise ValueError(f"Unsupported pad_mode '{pad_mode}': use 'center' or 'right'.")
        return arr[start : start + target_length]

    pad_total = target_length - n_samples
    if pad_mode == "center":
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
    elif pad_mode == "right":
        pad_left = 0
        pad_right = pad_total
    else:
        raise ValueError(f"Unsupported pad_mode '{pad_mode}': use 'center' or 'right'.")

    return np.pad(arr, (pad_left, pad_right), mode="constant", constant_values=0.0).astype(
        np.float32
    )


def load_and_preprocess_audio(
    filepath: str | Path,
    sr: int = DEFAULT_SAMPLE_RATE,
    duration_sec: float = DEFAULT_DURATION_SEC,
    trim_silence: bool = True,
    top_db: int = DEFAULT_TOP_DB,
    normalize: bool = True,
) -> np.ndarray:
    """Load an audio file as mono, optionally trim silence, fix duration, and normalize."""
    import librosa  # type: ignore import-not-found

    y, _ = librosa.load(str(filepath), sr=sr, mono=True)
    if trim_silence and y.size > 0:
        y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
        if y_trimmed.size > 0:
            y = y_trimmed

    target_samples = int(round(sr * duration_sec))
    y_fixed = fix_audio_length(y, target_length=target_samples, pad_mode="center")

    if normalize:
        y_fixed = normalize_waveform(y_fixed)

    return y_fixed


def _summarize_2d_feature(feat: np.ndarray) -> np.ndarray:
    """Compute concatenated per-channel mean and standard deviation across time frames."""
    mean = np.mean(feat, axis=1)
    std = np.std(feat, axis=1)
    return np.concatenate([mean, std], axis=0).astype(np.float32)


def extract_classical_features(
    y: np.ndarray,
    sr: int = DEFAULT_SAMPLE_RATE,
    n_mfcc: int = DEFAULT_N_MFCC,
) -> np.ndarray:
    """Extract a fixed-size 1D acoustic summary vector for classical ML baselines.

    Includes mean and std of:
    - MFCCs, Delta MFCCs, Delta-Delta MFCCs (6 * n_mfcc features)
    - Zero-Crossing Rate, Spectral Centroid, Spectral Bandwidth, Spectral Rolloff, RMS (10 features)
    """
    import librosa  # type: ignore import-not-found

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta_mfcc = librosa.feature.delta(mfcc)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)

    zcr = librosa.feature.zero_crossing_rate(y=y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)

    parts = [
        _summarize_2d_feature(mfcc),
        _summarize_2d_feature(delta_mfcc),
        _summarize_2d_feature(delta2_mfcc),
        _summarize_2d_feature(zcr),
        _summarize_2d_feature(centroid),
        _summarize_2d_feature(bandwidth),
        _summarize_2d_feature(rolloff),
        _summarize_2d_feature(rms),
    ]
    return np.concatenate(parts, axis=0).astype(np.float32)


def extract_log_mel_spectrogram(
    y: np.ndarray,
    sr: int = DEFAULT_SAMPLE_RATE,
    n_mels: int = DEFAULT_N_MELS,
    n_fft: int = 1024,
    hop_length: int = 512,
    fmax: int = 8000,
    standardize: bool = True,
) -> np.ndarray:
    """Extract a 2D log-Mel-spectrogram (n_mels x time_frames) for deep learning models."""
    import librosa  # type: ignore import-not-found

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=fmax,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    if standardize:
        mean = float(np.mean(mel_db))
        std = float(np.std(mel_db))
        mel_db = ((mel_db - mean) / (std + 1e-6)).astype(np.float32)
    return mel_db


def extract_features_for_dataframe(
    df: Any,
    sr: int = DEFAULT_SAMPLE_RATE,
    duration_sec: float = DEFAULT_DURATION_SEC,
    n_mfcc: int = DEFAULT_N_MFCC,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract classical feature matrix X, emotion labels y, and split array from metadata df."""
    features: list[np.ndarray] = []
    labels: list[str] = []
    splits: list[str] = []

    total = len(df)
    for idx, row in enumerate(df.itertuples(index=False), start=1):
        y_audio = load_and_preprocess_audio(
            row.filepath,
            sr=sr,
            duration_sec=duration_sec,
        )
        feat = extract_classical_features(y_audio, sr=sr, n_mfcc=n_mfcc)
        features.append(feat)
        labels.append(str(row.emotion))
        splits.append(str(row.split))

        if verbose and (idx % 200 == 0 or idx == total):
            print(f"Processed {idx}/{total} audio clips")

    X = np.vstack(features).astype(np.float32)
    y_arr = np.asarray(labels)
    split_arr = np.asarray(splits)
    return X, y_arr, split_arr
