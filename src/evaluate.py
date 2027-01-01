"""Error analysis and model benchmark comparison utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def top_confused_pairs(
    confusion_matrix: list[list[int]] | np.ndarray,
    labels: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return the most frequent off-diagonal (true -> predicted) confusions."""
    cm = np.asarray(confusion_matrix, dtype=int)
    if cm.shape != (len(labels), len(labels)):
        raise ValueError(
            f"Confusion matrix shape {cm.shape} does not match {len(labels)} labels."
        )

    pairs: list[dict[str, Any]] = []
    row_totals = cm.sum(axis=1)

    for i, true_label in enumerate(labels):
        total_true = int(row_totals[i])
        for j, pred_label in enumerate(labels):
            if i == j:
                continue
            count = int(cm[i, j])
            if count > 0:
                pairs.append(
                    {
                        "true_emotion": true_label,
                        "predicted_emotion": pred_label,
                        "count": count,
                        "pct_of_true": round(count / max(total_true, 1) * 100.0, 2),
                    }
                )

    pairs.sort(key=lambda item: (-item["count"], -item["pct_of_true"]))
    return pairs[:top_k]


def breakdown_accuracy_by_group(
    groups: list[Any] | np.ndarray,
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
) -> list[dict[str, Any]]:
    """Compute sample count and accuracy per metadata group (e.g. intensity, actor_id)."""
    group_arr = np.asarray(groups)
    true_arr = np.asarray(y_true)
    pred_arr = np.asarray(y_pred)

    if not (len(group_arr) == len(true_arr) == len(pred_arr)):
        raise ValueError("groups, y_true, and y_pred must have the same length.")

    rows: list[dict[str, Any]] = []
    for val in sorted(set(group_arr.tolist()), key=str):
        mask = group_arr == val
        n = int(np.sum(mask))
        acc = float(np.mean(true_arr[mask] == pred_arr[mask])) if n > 0 else 0.0
        rows.append({"group": val, "count": n, "accuracy": round(acc, 4)})
    return rows


def collect_misclassified_samples(
    records: list[dict[str, Any]],
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    probs: np.ndarray | None = None,
    class_names: list[str] | None = None,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Collect misclassified test examples, ordered by predicted confidence if available."""
    if not (len(records) == len(y_true) == len(y_pred)):
        raise ValueError("records, y_true, and y_pred must have the same length.")

    class_to_idx = {name: i for i, name in enumerate(class_names)} if class_names else {}
    mistakes: list[dict[str, Any]] = []

    for idx, (rec, true_lbl, pred_lbl) in enumerate(zip(records, y_true, y_pred)):
        if str(true_lbl) == str(pred_lbl):
            continue

        conf: float | None = None
        if probs is not None and pred_lbl in class_to_idx:
            conf = round(float(probs[idx, class_to_idx[pred_lbl]]), 4)

        mistakes.append(
            {
                "filename": rec.get("filename"),
                "filepath": rec.get("filepath"),
                "actor_id": rec.get("actor_id"),
                "intensity": rec.get("intensity"),
                "true_emotion": str(true_lbl),
                "predicted_emotion": str(pred_lbl),
                "confidence": conf,
            }
        )

    mistakes.sort(
        key=lambda m: (m["confidence"] is not None, m["confidence"] or 0.0),
        reverse=True,
    )
    return mistakes[:limit]


def load_benchmark_metrics(models_dir: str | Path = "models") -> list[dict[str, Any]]:
    """Load saved test metrics for baseline, CRNN, and Wav2Vec2 models if present."""
    root = Path(models_dir)
    candidates = [
        ("Classical Baseline", root / "baseline" / "baseline_metrics.json"),
        ("CRNN (Mel-Spec)", root / "crnn" / "crnn_metrics.json"),
        ("Wav2Vec2-base", root / "wav2vec2" / "wav2vec2_metrics.json"),
    ]

    rows: list[dict[str, Any]] = []
    for default_label, path in candidates:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        test_res = payload.get("test_results", {})
        model_label = default_label
        if "best_model_name" in payload:
            model_label = f"Baseline ({payload['best_model_name']})"

        rows.append(
            {
                "model": model_label,
                "accuracy": test_res.get("accuracy"),
                "macro_f1": test_res.get("macro_f1"),
                "weighted_f1": test_res.get("weighted_f1"),
                "source": str(path),
            }
        )
    return rows
