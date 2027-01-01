"""Transfer learning with pretrained Wav2Vec2 for speech emotion recognition."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.augment import augment_waveform
from src.baseline import evaluate_predictions
from src.preprocess import DEFAULT_DURATION_SEC, DEFAULT_SAMPLE_RATE, load_and_preprocess_audio
from src.train import compute_class_weights, set_seed

DEFAULT_WAV2VEC2_MODEL = "facebook/wav2vec2-base"


class Wav2Vec2EmotionDataset(Dataset):
    """Caches 16 kHz waveforms and prepares raw audio batches for Wav2Vec2."""

    def __init__(
        self,
        filepaths: list[str],
        labels: list[str],
        class_names: list[str],
        sr: int = DEFAULT_SAMPLE_RATE,
        duration_sec: float = DEFAULT_DURATION_SEC,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.class_names = list(class_names)
        self.label_to_idx = {name: i for i, name in enumerate(self.class_names)}
        self.targets = [self.label_to_idx[lbl] for lbl in labels]
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.waveforms: list[np.ndarray] = [
            load_and_preprocess_audio(fp, sr=sr, duration_sec=duration_sec)
            for fp in filepaths
        ]

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        y = self.waveforms[idx]
        if self.augment:
            y = augment_waveform(y, rng=self.rng)
        return y, self.targets[idx]


def _make_collate_fn(feature_extractor: Any, sr: int):
    def collate(batch: list[tuple[np.ndarray, int]]) -> dict[str, torch.Tensor]:
        waves, targets = zip(*batch)
        encoded = feature_extractor(
            list(waves),
            sampling_rate=sr,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(targets, dtype=torch.long)
        return encoded

    return collate


@torch.no_grad()
def _eval_wav2vec2(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for batch in loader:
        input_values = batch["input_values"].to(device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_values=input_values, attention_mask=attention_mask)
        loss = criterion(outputs.logits, labels)
        total_loss += float(loss.item()) * input_values.size(0)

        probs = torch.softmax(outputs.logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_targets.append(labels.cpu().numpy())

    n_samples = sum(len(t) for t in all_targets)
    return {
        "loss": total_loss / max(n_samples, 1),
        "probs": np.concatenate(all_probs, axis=0),
        "preds": np.concatenate(all_preds, axis=0),
        "targets": np.concatenate(all_targets, axis=0),
    }


def train_wav2vec2(
    df: Any,
    model_name: str = DEFAULT_WAV2VEC2_MODEL,
    save_dir: str | Path = "models/wav2vec2",
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    patience: int = 4,
    freeze_feature_encoder: bool = True,
    seed: int = 42,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Fine-tune a pretrained Wav2Vec2 classifier on speaker-independent splits."""
    from transformers import (  # type: ignore import-not-found
        AutoFeatureExtractor,
        AutoModelForAudioClassification,
        get_cosine_schedule_with_warmup,
    )

    set_seed(seed)
    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = device.type == "cuda"

    class_names = sorted(df["emotion"].unique().tolist())
    label2id = {name: i for i, name in enumerate(class_names)}
    id2label = {i: name for i, name in enumerate(class_names)}

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    collate_fn = _make_collate_fn(feature_extractor, sr=DEFAULT_SAMPLE_RATE)

    train_ds = Wav2Vec2EmotionDataset(
        train_df["filepath"].tolist(),
        train_df["emotion"].tolist(),
        class_names=class_names,
        augment=True,
        seed=seed,
    )
    val_ds = Wav2Vec2EmotionDataset(
        val_df["filepath"].tolist(),
        val_df["emotion"].tolist(),
        class_names=class_names,
        augment=False,
    )
    test_ds = Wav2Vec2EmotionDataset(
        test_df["filepath"].tolist(),
        test_df["emotion"].tolist(),
        class_names=class_names,
        augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = AutoModelForAudioClassification.from_pretrained(
        model_name,
        num_labels=len(class_names),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    if freeze_feature_encoder and hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()
    model.to(device)

    class_weights = compute_class_weights(train_ds.targets, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(int(0.1 * total_steps), 1),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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

        for batch in train_loader:
            input_values = batch["input_values"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_values=input_values, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item()) * input_values.size(0)
            preds = torch.argmax(outputs.logits, dim=1)
            correct += int((preds == labels).sum().item())
            total += input_values.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_out = _eval_wav2vec2(model, val_loader, device, criterion)
        val_true = np.array([class_names[i] for i in val_out["targets"]])
        val_pred = np.array([class_names[i] for i in val_out["preds"]])
        val_metrics = evaluate_predictions(val_true, val_pred, class_names=class_names)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_out["loss"], 4),
                "val_acc": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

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
            f"macro_f1={val_metrics['macro_f1']:.3f}"
        )

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best val_macro_f1={best_val_f1:.4f}).")
            break

    model.load_state_dict(best_state)
    test_out = _eval_wav2vec2(model, test_loader, device, criterion)
    test_true = np.array([class_names[i] for i in test_out["targets"]])
    test_pred = np.array([class_names[i] for i in test_out["preds"]])
    test_metrics = evaluate_predictions(test_true, test_pred, class_names=class_names)

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    feature_extractor.save_pretrained(out_dir)

    with (out_dir / "wav2vec2_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with (out_dir / "wav2vec2_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "base_model": model_name,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "test_results": test_metrics,
            },
            handle,
            indent=2,
        )

    return {
        "model": model,
        "feature_extractor": feature_extractor,
        "save_dir": str(out_dir),
        "class_names": class_names,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "history": history,
        "test_results": test_metrics,
        "test_probs": test_out["probs"],
        "test_predictions": test_pred,
    }
