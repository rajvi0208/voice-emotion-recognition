"""Unit tests for error analysis and benchmark comparison utilities."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.evaluate import (
    breakdown_accuracy_by_group,
    collect_misclassified_samples,
    load_benchmark_metrics,
    top_confused_pairs,
)


class TestEvaluationHelpers(unittest.TestCase):
    def test_top_confused_pairs_ignores_diagonal_and_sorts(self) -> None:
        labels = ["angry", "calm", "neutral"]
        cm = np.array(
            [
                [10, 0, 0],
                [1, 5, 4],
                [0, 2, 8],
            ]
        )
        pairs = top_confused_pairs(cm, labels, top_k=2)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["true_emotion"], "calm")
        self.assertEqual(pairs[0]["predicted_emotion"], "neutral")
        self.assertEqual(pairs[0]["count"], 4)
        self.assertAlmostEqual(pairs[0]["pct_of_true"], 40.0, places=2)
        self.assertEqual(pairs[1]["true_emotion"], "neutral")
        self.assertEqual(pairs[1]["predicted_emotion"], "calm")
        self.assertEqual(pairs[1]["count"], 2)

    def test_top_confused_pairs_rejects_mismatched_shape(self) -> None:
        with self.assertRaises(ValueError):
            top_confused_pairs(np.zeros((2, 2), dtype=int), ["a", "b", "c"])

    def test_breakdown_accuracy_by_group(self) -> None:
        groups = ["normal", "normal", "strong", "strong"]
        y_true = ["happy", "sad", "angry", "angry"]
        y_pred = ["happy", "happy", "angry", "angry"]

        rows = breakdown_accuracy_by_group(groups, y_true, y_pred)
        by_group = {r["group"]: r for r in rows}
        self.assertEqual(by_group["normal"]["count"], 2)
        self.assertAlmostEqual(by_group["normal"]["accuracy"], 0.5, places=4)
        self.assertEqual(by_group["strong"]["count"], 2)
        self.assertAlmostEqual(by_group["strong"]["accuracy"], 1.0, places=4)

    def test_collect_misclassified_samples_ranks_by_confidence(self) -> None:
        records = [
            {"filename": "a.wav", "filepath": "/tmp/a.wav", "actor_id": 22, "intensity": "normal"},
            {"filename": "b.wav", "filepath": "/tmp/b.wav", "actor_id": 23, "intensity": "strong"},
            {"filename": "c.wav", "filepath": "/tmp/c.wav", "actor_id": 24, "intensity": "normal"},
        ]
        y_true = ["happy", "sad", "angry"]
        y_pred = ["happy", "neutral", "happy"]
        class_names = ["angry", "happy", "neutral", "sad"]
        probs = np.array(
            [
                [0.05, 0.90, 0.03, 0.02],
                [0.05, 0.10, 0.60, 0.25],
                [0.10, 0.85, 0.03, 0.02],
            ]
        )

        mistakes = collect_misclassified_samples(
            records, y_true, y_pred, probs=probs, class_names=class_names, limit=5
        )
        self.assertEqual(len(mistakes), 2)
        self.assertEqual(mistakes[0]["filename"], "c.wav")
        self.assertAlmostEqual(mistakes[0]["confidence"], 0.85, places=4)
        self.assertEqual(mistakes[1]["filename"], "b.wav")

    def test_load_benchmark_metrics_reads_available_models(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "baseline").mkdir()
            (root / "crnn").mkdir()
            (root / "baseline" / "baseline_metrics.json").write_text(
                json.dumps(
                    {
                        "best_model_name": "svm_rbf",
                        "test_results": {"accuracy": 0.58, "macro_f1": 0.56, "weighted_f1": 0.57},
                    }
                ),
                encoding="utf-8",
            )
            (root / "crnn" / "crnn_metrics.json").write_text(
                json.dumps(
                    {
                        "test_results": {"accuracy": 0.71, "macro_f1": 0.69, "weighted_f1": 0.70},
                    }
                ),
                encoding="utf-8",
            )

            rows = load_benchmark_metrics(root)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["model"], "Baseline (svm_rbf)")
            self.assertAlmostEqual(rows[1]["macro_f1"], 0.69, places=4)


if __name__ == "__main__":
    unittest.main()
