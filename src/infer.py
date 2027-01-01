"""Inference helpers for loading saved checkpoints and predicting on audio files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.models.crnn import EmotionCRNN
from src.preprocess import (
    DEFAULT_DURATION_SEC,
    DEFAULT_N_MELS,
    DEFAULT_SAMPLE_RATE,
    extract_log_mel_spectrogram,
    load_and_preprocess_audio,
)


def load_crnn_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[EmotionCRNN, dict[str, Any]]:
    """Load a saved EmotionCRNN checkpoint and return (model, metadata)."""
    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    payload = torch.load(str(checkpoint_path), map_location=target_device, weights_only=False)
    class_names = list(payload["class_names"])

    model = EmotionCRNN(num_classes=len(class_names))
    model.load_state_dict(payload["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, payload


@torch.no_grad()
def predict_crnn_audio(
    waveform: np.ndarray,
    model: EmotionCRNN,
    class_names: list[str],
    sr: int = DEFAULT_SAMPLE_RATE,
    n_mels: int = DEFAULT_N_MELS,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Predict emotion probabilities from a preprocessed 1D waveform."""
    target_device = torch.device(
        device if device is not None else next(model.parameters()).device
    )
    mel = extract_log_mel_spectrogram(waveform, sr=sr, n_mels=n_mels, standardize=True)
    tensor = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(target_device)

    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    best_idx = int(np.argmax(probs))

    prob_map = {name: round(float(probs[i]), 4) for i, name in enumerate(class_names)}
    return {
        "predicted_emotion": class_names[best_idx],
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": prob_map,
        "mel_spectrogram": mel,
    }


def predict_crnn_file(
    filepath: str | Path,
    model: EmotionCRNN,
    checkpoint_meta: dict[str, Any],
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Load an audio file, preprocess it, and return CRNN emotion predictions."""
    sr = int(checkpoint_meta.get("sample_rate", DEFAULT_SAMPLE_RATE))
    duration_sec = float(checkpoint_meta.get("duration_sec", DEFAULT_DURATION_SEC))
    n_mels = int(checkpoint_meta.get("n_mels", DEFAULT_N_MELS))
    class_names = list(checkpoint_meta["class_names"])

    y = load_and_preprocess_audio(filepath, sr=sr, duration_sec=duration_sec)
    result = predict_crnn_audio(
        y,
        model=model,
        class_names=class_names,
        sr=sr,
        n_mels=n_mels,
        device=device,
    )
    result["waveform"] = y
    result["sample_rate"] = sr
    return result
