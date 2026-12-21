"""Classical machine learning baseline models for Voice Emotion Recognition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def build_baseline_models(random_state: int = 42) -> dict[str, Any]:
    """Create standardized scikit-learn pipelines for classical baseline comparison."""
    from sklearn.ensemble import RandomForestClassifier  # type: ignore import-not-found
    from sklearn.linear_model import LogisticRegression  # type: ignore import-not-found
    from sklearn.pipeline import make_pipeline  # type: ignore import-not-found
    from sklearn.preprocessing import StandardScaler  # type: ignore import-not-found
    from sklearn.svm import SVC  # type: ignore import-not-found

    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        "svm_rbf": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=3.0,
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        "random_forest": make_pipeline(
            StandardScaler(),
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, Weighted-F1, classification report, and confusion matrix."""
    from sklearn.metrics import (  # type: ignore import-not-found
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
    )

    labels = class_names if class_names is not None else sorted(set(y_true) | set(y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "labels": list(labels),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def train_and_evaluate_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str] | None = None,
    save_dir: str | Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train all classical baselines, pick the best by val Macro-F1, and evaluate on test."""
    labels = class_names if class_names is not None else sorted(set(y_train) | set(y_val) | set(y_test))
    models = build_baseline_models(random_state=random_state)

    val_results: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_val_f1 = -1.0
    best_model: Any = None

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        val_pred = pipeline.predict(X_val)
        metrics = evaluate_predictions(y_val, val_pred, class_names=labels)
        val_results[name] = metrics

        if metrics["macro_f1"] > best_val_f1:
            best_val_f1 = metrics["macro_f1"]
            best_name = name
            best_model = pipeline

    test_pred = best_model.predict(X_test)
    test_metrics = evaluate_predictions(y_test, test_pred, class_names=labels)

    summary: dict[str, Any] = {
        "best_model_name": best_name,
        "validation_results": val_results,
        "test_results": test_metrics,
    }

    if save_dir is not None:
        import joblib  # type: ignore import-not-found

        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, out_dir / f"{best_name}.joblib")
        with (out_dir / "baseline_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    return {
        **summary,
        "best_model": best_model,
        "test_predictions": test_pred,
    }
