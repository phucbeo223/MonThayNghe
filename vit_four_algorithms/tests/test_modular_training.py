"""Regression checks for the separated training and evaluation stages."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skin_vit.config import ALGORITHMS, LABELS, PROJECT
from skin_vit.training.evaluate import evaluate_selected
from skin_vit.training.search import search_classifiers


class ModularTrainingTests(unittest.TestCase):
    def test_project_paths_still_point_to_repository_root(self):
        self.assertEqual(PROJECT, Path(__file__).resolve().parents[1])

    def test_search_then_test_preserves_selection_and_saved_predictions(self):
        features, indices = make_classification(
            n_samples=140, n_features=12, n_informative=9, n_redundant=0,
            n_classes=7, n_clusters_per_class=1, random_state=4,
        )
        labels = np.asarray(LABELS)[indices]
        split_features = {
            "train": features[:98], "validation": features[98:119],
            "test": features[119:],
        }
        targets = {
            "train": labels[:98], "validation": labels[98:119],
            "test": labels[119:],
        }
        test_frame = pd.DataFrame({
            "image_id": [f"test-{i}" for i in range(21)],
            "lesion_id": [f"lesion-{i}" for i in range(21)],
            "dx": targets["test"],
        })
        args = SimpleNamespace(seed=42, smoke=True, threads=1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            selected, trials, winner = search_classifiers(
                args, output, split_features, targets,
            )
            selection_path = output / "selection.json"
            selection_before = selection_path.read_bytes()
            expected = max(ALGORITHMS, key=lambda name: selected[name]["validation"]["macro_f1"])
            self.assertEqual(winner, expected)
            self.assertEqual(len(trials), 4)
            summary = evaluate_selected(
                args, output, {"test": test_frame}, split_features, targets, selected, winner,
            )
            self.assertEqual(selection_path.read_bytes(), selection_before)
            self.assertEqual(summary.loc[summary.selected, "algorithm"].tolist(), [winner])
            for algorithm in ALGORITHMS:
                with self.subTest(algorithm=algorithm):
                    pipeline = joblib.load(output / "models" / f"{algorithm}.joblib")
                    np.testing.assert_allclose(pipeline["scale"].mean_, split_features["train"].mean(axis=0))
                    folder = output / "evaluation" / algorithm
                    saved = pd.read_csv(folder / "predictions.csv")
                    np.testing.assert_array_equal(saved.prediction, pipeline.predict(split_features["test"]))
                    matrix = pd.read_csv(folder / "confusion_matrix.csv", index_col=0)
                    self.assertEqual(matrix.to_numpy().sum(), len(test_frame))
                    meanings = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
                    self.assertEqual(meanings["labels"], LABELS)


if __name__ == "__main__":
    unittest.main()
