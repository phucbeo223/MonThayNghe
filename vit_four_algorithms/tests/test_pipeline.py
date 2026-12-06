import sys
import tempfile
import unittest
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skin_vit.config import ALGORITHMS, LABELS
from skin_vit.data.features import extract_features
from skin_vit.data.splits import validate_disjoint
from skin_vit.models.classifiers import candidates
from skin_vit.models.predictor import Predictor
from skin_vit.models.probabilities import class_probabilities, fit_svm_calibration, load_svm_calibration
from skin_vit.models.scores import model_scores


class PipelineTests(unittest.TestCase):
    def test_svm_probability_calibration_survives_manifest_roundtrip(self):
        from sklearn.linear_model import LogisticRegression

        X, indices = make_classification(n_samples=280, n_features=12, n_informative=9,
                                         n_classes=7, n_clusters_per_class=1, random_state=4)
        labels = np.asarray(LABELS)[indices]
        _, svm = next(candidates("SVM", smoke=True))
        svm.fit(X[:140], labels[:140])
        record = fit_svm_calibration(svm, X[140:245], labels[140:245], "model-a")
        manifest = {"model_sha256": {"SVM": "model-a"}, "svm_calibration": json.loads(json.dumps(record))}
        probabilities = class_probabilities(svm, X[245:], load_svm_calibration(manifest))
        reference = LogisticRegression(max_iter=1000).fit(svm.decision_function(X[140:245]), labels[140:245])
        np.testing.assert_allclose(probabilities, reference.predict_proba(svm.decision_function(X[245:])))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        manifest["model_sha256"]["SVM"] = "model-b"
        with self.assertRaises(ValueError):
            load_svm_calibration(manifest)

    def test_rejects_same_lesion_with_different_images(self):
        frames = {
            "train": pd.DataFrame({"image_id": ["a"], "lesion_id": ["same"], "image_path": ["a.jpg"]}),
            "test": pd.DataFrame({"image_id": ["b"], "lesion_id": ["same"], "image_path": ["b.jpg"]}),
        }
        with self.assertRaisesRegex(ValueError, "lesion_id"):
            validate_disjoint(frames)

    def test_copied_source_cannot_cross_split_with_new_sample_id(self):
        frames = {
            "train": pd.DataFrame({"image_id": ["a__copy001"], "source_image_id": ["a"], "lesion_id": ["l1"], "image_path": ["a-copy.jpg"]}),
            "test": pd.DataFrame({"image_id": ["a"], "lesion_id": ["l2"], "image_path": ["a.jpg"]}),
        }
        with self.assertRaisesRegex(ValueError, "source_image_id"):
            validate_disjoint(frames)

    def test_identical_file_hash_cannot_cross_split(self):
        frames = {
            "train": pd.DataFrame({"image_id": ["a"], "lesion_id": ["l1"], "image_path": ["a.jpg"], "sha256": ["same-content"]}),
            "test": pd.DataFrame({"image_id": ["b"], "lesion_id": ["l2"], "image_path": ["b.jpg"], "sha256": ["same-content"]}),
        }
        with self.assertRaisesRegex(ValueError, "identical image hashes"):
            validate_disjoint(frames)

    def test_cached_features_cannot_silently_swap_image_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.npz"
            np.savez(path, features=np.zeros((2, 768)), image_ids=np.array(["b", "a"]))
            frame = pd.DataFrame({"image_id": ["a", "b"]})
            with self.assertRaisesRegex(ValueError, "row order"):
                extract_features(None, "cpu", frame, path)

    def test_smoke_models_cannot_be_deployed_for_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "manifest.json").write_text(
                json.dumps({"complete": True, "smoke": True}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "smoke"):
                Predictor(directory, "cpu")

    def test_saved_classifiers_match_and_scaler_uses_train_only(self):
        features, indices = make_classification(
            n_samples=140, n_features=12, n_informative=9,
            n_redundant=0, n_classes=7, n_clusters_per_class=1, random_state=4,
        )
        labels = np.array(LABELS)[indices]
        # Held-out features deliberately have a different mean.
        held_out = features[:7] + 15
        with tempfile.TemporaryDirectory() as directory:
            for algorithm in ALGORITHMS:
                with self.subTest(algorithm=algorithm):
                    _, pipeline = next(candidates(algorithm, smoke=True))
                    pipeline.fit(features, labels)
                    np.testing.assert_allclose(pipeline["scale"].mean_, features.mean(axis=0))
                    expected = pipeline.predict(held_out)
                    path = Path(directory) / f"{algorithm}.joblib"
                    joblib.dump(pipeline, path)
                    restored = joblib.load(path)
                    np.testing.assert_array_equal(restored.predict(held_out), expected)
                    scores, meaning = model_scores(restored, held_out)
                    self.assertEqual(scores.shape, (7, 7))
                    self.assertTrue(np.isfinite(scores).all())
                    if algorithm == "SVM":
                        self.assertIn("không phải xác suất", meaning)
                    else:
                        np.testing.assert_allclose(scores.sum(axis=1), 1)


if __name__ == "__main__":
    unittest.main()
