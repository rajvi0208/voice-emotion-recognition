"""PyTorch dataset and training loop for spectrogram-based emotion recognition."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.augment import augment_waveform, spec_augment
from src.baseline import evaluate_predictions
from src.models.crnn import EmotionCRNN
from src.preprocess import (
    DEFAULT_DURATION_SEC,
    DEFAULT_N_MELS,
    DEFAULT_SAMPLE_RATE,
    extract_log_mel_spectrogram,
    load_and_preprocess_audio,
)


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducible training runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SpectrogramDataset(Dataset):
    """Dataset that caches preprocessed waveforms and computes log-Mel-spectrograms."""

    def __init__(
        self,
        filepaths: list[str],
        labels: list[str],
        class_names: list[str],
        sr: int = DEFAULT_SAMPLE_RATE,
        duration_sec: float = DEFAULT_DURATION_SEC,
        n_mels: int = DEFAULT_N_MELS,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.filepaths = list(filepaths)
        self.class_names = list(class_names)
        self.label_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.targets = [self.label_to_idx[lbl] for lbl in labels]
        self.sr = sr
        self.duration_sec = duration_sec
        self.n_mels = n_mels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        # Preload normalized 1D waveforms (~0.2 MB per 3s clip) so epochs run quickly.
        self.waveforms: list[np.ndarray] = [
            load_and_preprocess_audio(fp, sr=sr, duration_sec=duration_sec)
            for fp in self.filepaths
        ]

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        y = self.waveforms[idx]
        if self.augment:
            y = augment_waveform(y, rng=self.rng)

        mel = extract_log_mel_spectrogram(y, sr=self.sr, n_mels=self.n_mels, standardize=True)
        if self.augment:
            mel = spec_augment(mel, rng=self.rng)

        tensor = torch.from_numpy(mel).unsqueeze(0)  # (1, n_mels, time_frames)
        return tensor, self.targets[idx]


def compute_class_weights(targets: list[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency weights normalized to mean 1.0."""
    counts = np.bincount(np.asarray(targets), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(targets) / (num_classes * counts)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    """Run inference over a DataLoader and return loss, probabilities, and predictions."""
    model.eval()
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        if criterion is not None:
            loss = criterion(logits, y_batch)
            total_loss += float(loss.item()) * x_batch.size(0)

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

    n_samples = sum(len(t) for t in all_targets)
    return {
        "loss": total_loss / max(n_samples, 1),
        "probs": np.concatenate(all_probs, axis=0),
        "preds": np.concatenate(all_preds, axis=0),
        "targets": np.concatenate(all_targets, axis=0),
    }


def train_crnn(
    df: Any,
    save_dir: str | Path = "models/crnn",
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    n_mels: int = DEFAULT_N_MELS,
    seed: int = 42,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Train EmotionCRNN on speaker-independent splits and evaluate best checkpoint on test."""
    set_seed(seed)
    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    class_names = sorted(df["emotion"].unique().tolist())
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    train_ds = SpectrogramDataset(
        train_df["filepath"].tolist(),
        train_df["emotion"].tolist(),
        class_names=class_names,
        n_mels=n_mels,
        augment=True,
        seed=seed,
    )
    val_ds = SpectrogramDataset(
        val_df["filepath"].tolist(),
        val_df["emotion"].tolist(),
        class_names=class_names,
        n_mels=n_mels,
        augment=False,
    )
    test_ds = SpectrogramDataset(
        test_df["filepath"].tolist(),
        test_df["emotion"].tolist(),
        class_names=class_names,
        n_mels=n_mels,
        augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = EmotionCRNN(num_classes=len(class_names)).to(device)
    class_weights = compute_class_weights(train_ds.targets, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * x_batch.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == y_batch).sum().item())
            total += x_batch.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_out = predict_loader(model, val_loader, device, criterion=criterion)
        val_true_lbl = np.array([class_names[i] for i in val_out["targets"]])
        val_pred_lbl = np.array([class_names[i] for i in val_out["preds"]])
        val_metrics = evaluate_predictions(val_true_lbl, val_pred_lbl, class_names=class_names)

        scheduler.step(val_metrics["macro_f1"])
        current_lr = float(optimizer.param_groups[0]["lr"])

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_out["loss"], 4),
            "val_acc": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val_loss={val_out['loss']:.4f} acc={val_metrics['accuracy']:.3f} "
            f"macro_f1={val_metrics['macro_f1']:.3f} | lr={current_lr:.1e}"
        )

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best val_macro_f1={best_val_f1:.4f} @ epoch {best_epoch}).")
            break

    model.load_state_dict(best_state)
    test_out = predict_loader(model, test_loader, device, criterion=criterion)
    test_true_lbl = np.array([class_names[i] for i in test_out["targets"]])
    test_pred_lbl = np.array([class_names[i] for i in test_out["preds"]])
    test_metrics = evaluate_predictions(test_true_lbl, test_pred_lbl, class_names=class_names)

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "best_crnn.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "class_names": class_names,
            "n_mels": n_mels,
            "sample_rate": DEFAULT_SAMPLE_RATE,
            "duration_sec": DEFAULT_DURATION_SEC,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_f1,
            "test_metrics": test_metrics,
        },
        checkpoint_path,
    )

    with (out_dir / "crnn_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with (out_dir / "crnn_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "test_results": test_metrics,
            },
            handle,
            indent=2,
        )

    return {
        "model": model,
        "checkpoint_path": str(checkpoint_path),
        "class_names": class_names,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "history": history,
        "test_results": test_metrics,
        "test_probs": test_out["probs"],
        "test_predictions": test_pred_lbl,
    }
