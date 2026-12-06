"""Upload validation, grouped holdouts, background jobs and model switching."""

import io
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skin_vit.config import LABELS
from skin_vit.data.splits import load_splits, validate_disjoint
from skin_vit.data.uploads import prepare_uploaded_dataset
from skin_vit.files import write_json
from skin_vit.training.jobs import RetrainingManager
from skin_vit.ui.controller import AppController


def image_bytes(label_index, index):
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), (label_index * 30, index * 17 % 256, index // 15)).save(buffer, format="PNG")
    return buffer.getvalue()


def make_archive(directory, count=5, metadata=False, patients=False, extra=None):
    archive_path = Path(directory) / "images.zip"
    rows = []
    with zipfile.ZipFile(archive_path, "w") as archive:
        for label_index, label in enumerate(LABELS):
            for index in range(count):
                name = f"{label}/{index}.png"
                archive.writestr(name, image_bytes(label_index, index))
                rows.append({"image_path": name, "dx": label, "lesion_id": f"lesion_{label}_{index}"})
                if patients:
                    rows[-1]["patient_id"] = f"patient_{index}"
        if metadata or patients:
            archive.writestr("metadata.csv", pd.DataFrame(rows).to_csv(index=False))
        if extra:
            archive.writestr(*extra)
    return archive_path


def single_image(directory, label_index=0, index=80, **metadata):
    path = Path(directory) / "new.png"
    path.write_bytes(image_bytes(label_index, index))
    csv = Path(directory) / "new.csv"
    pd.DataFrame([{"image_path": path.name, "dx": LABELS[label_index], "lesion_id": "new_lesion", **metadata}]).to_csv(csv, index=False)
    return path, csv


class UploadTests(unittest.TestCase):
    def test_folder_zip_deduplicates_and_splits_all_classes_without_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = make_archive(directory, extra=("akiec/copy.png", image_bytes(0, 0)))
            splits, summary = prepare_uploaded_dataset([archive], None, Path(directory) / "dataset")
            frames = load_splits(splits)
            self.assertEqual(summary["uploaded_images"], 36)
            self.assertEqual(summary["duplicate_uploads_removed"], 1)
            self.assertEqual(sum(summary["split_counts"].values()), 35)
            self.assertFalse(summary["metadata_supplied"])
            for frame in frames.values():
                self.assertEqual(set(frame.dx), set(LABELS))
            validate_disjoint(frames)
            again, _ = prepare_uploaded_dataset([archive], None, Path(directory) / "again")
            for split, frame in load_splits(again).items():
                self.assertEqual(set(frame.sha256), set(frames[split].sha256))

    def test_patient_with_several_classes_is_kept_in_one_split(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = make_archive(directory, patients=True)
            splits, summary = prepare_uploaded_dataset([archive], None, Path(directory) / "dataset")
            frames = load_splits(splits)
            self.assertTrue(summary["metadata_supplied"])
            validate_disjoint(frames)
            self.assertEqual(sum(frame.patient_id.nunique() for frame in frames.values()), 5)

    def test_multiple_loose_images_with_csv_are_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            files, rows = [], []
            for label_index, label in enumerate(LABELS):
                for index in range(5):
                    path = Path(directory) / f"{label}_{index}.png"
                    path.write_bytes(image_bytes(label_index, index))
                    files.append(path)
                    rows.append({"image_path": path.name, "dx": label, "lesion_id": f"{label}_{index}"})
            metadata = Path(directory) / "labels.csv"
            pd.DataFrame(rows).to_csv(metadata, index=False, encoding="utf-8-sig")
            splits, _ = prepare_uploaded_dataset(files, metadata, Path(directory) / "dataset")
            self.assertEqual(sum(len(part) for part in load_splits(splits).values()), 35)

    def test_small_dataset_gives_actionable_error_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = make_archive(directory, count=4)
            with self.assertRaisesRegex(ValueError, "5 nhóm"):
                prepare_uploaded_dataset([archive], None, Path(directory) / "dataset")

    def test_rejects_conflicting_labels_for_identical_images(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = make_archive(directory, extra=("mel/wrong.png", image_bytes(0, 0)))
            with self.assertRaisesRegex(ValueError, "nhãn khác nhau"):
                prepare_uploaded_dataset([archive], None, Path(directory) / "dataset")

    def test_rejects_zip_path_traversal_without_writing_outside_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = make_archive(directory, extra=("../outside.png", image_bytes(0, 0)))
            with self.assertRaisesRegex(ValueError, "đường dẫn"):
                prepare_uploaded_dataset([archive], None, Path(directory) / "dataset")
            self.assertFalse((Path(directory) / "outside.png").exists())

    def test_rejects_corrupt_images(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = make_archive(directory, extra=("mel/broken.png", b"broken image"))
            with self.assertRaisesRegex(ValueError, "Ảnh hỏng"):
                prepare_uploaded_dataset([archive], None, Path(directory) / "dataset")

    def test_rejects_zip_bomb_sizes_before_extracting(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = make_archive(directory)
            with patch("skin_vit.data.uploads.MAX_TOTAL_BYTES", 10):
                with self.assertRaisesRegex(ValueError, "2 GB"):
                    prepare_uploaded_dataset([archive], None, Path(directory) / "dataset")
            self.assertEqual(list((Path(directory) / "dataset/images").iterdir()), [])

    def test_requires_csv_for_loose_images(self):
        with tempfile.TemporaryDirectory() as directory:
            image, _ = single_image(directory)
            with self.assertRaisesRegex(ValueError, "CSV"):
                prepare_uploaded_dataset([image], None, Path(directory) / "dataset")

    def test_append_preserves_held_out_rows_and_adds_only_to_train(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = make_archive(directory, metadata=True)
            base_splits, _ = prepare_uploaded_dataset([archive], None, Path(directory) / "base")
            before = load_splits(base_splits)
            original_csv = {split: (base_splits / f"{split}.csv").read_bytes() for split in before}
            image, metadata = single_image(directory)
            splits, summary = prepare_uploaded_dataset([image], metadata, Path(directory) / "append", base_splits=base_splits)
            after = load_splits(splits)
            self.assertEqual(summary["mode"], "append")
            self.assertEqual(len(after["train"]), len(before["train"]) + 1)
            for split in ("validation", "test"):
                pd.testing.assert_frame_equal(after[split], before[split])
            for split, data in original_csv.items():
                self.assertEqual((base_splits / f"{split}.csv").read_bytes(), data)

    def test_append_rejects_held_out_image_even_after_renaming_and_relabeling_group(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = make_archive(directory)
            base_splits, _ = prepare_uploaded_dataset([archive], None, Path(directory) / "base")
            held_out = load_splits(base_splits)["test"].iloc[0]
            image, metadata = single_image(directory)
            image.write_bytes(Path(held_out.image_path).read_bytes())
            pd.DataFrame([{"image_path": image.name, "dx": held_out.dx, "lesion_id": "renamed"}]).to_csv(metadata, index=False)
            with self.assertRaisesRegex(ValueError, "sha256"):
                prepare_uploaded_dataset([image], metadata, Path(directory) / "append", base_splits=base_splits)

    def test_patient_overlap_is_rejected_by_shared_split_validator(self):
        frames = {
            "train": pd.DataFrame({"image_id": ["a"], "lesion_id": ["l1"], "image_path": ["a.png"], "patient_id": ["same"]}),
            "test": pd.DataFrame({"image_id": ["b"], "lesion_id": ["l2"], "image_path": ["b.png"], "patient_id": ["same"]}),
        }
        with self.assertRaisesRegex(ValueError, "patient_id"):
            validate_disjoint(frames)


class JobTests(unittest.TestCase):
    def test_runs_in_subprocess_and_prevents_concurrent_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = RetrainingManager(Path(directory) / "runs")
            ready, release = threading.Event(), threading.Event()
            commands = []

            def launch(command, **kwargs):
                commands.append((command, kwargs))
                output = Path(command[command.index("--output") + 1])
                process = Mock(pid=123)

                def wait():
                    ready.set()
                    release.wait(5)
                    write_json(output / "manifest.json", {"complete": True, "smoke": False})
                    write_json(output / "status.json", {"status": "complete"})
                    return 0

                process.wait.side_effect = wait
                return process

            with patch.object(manager, "_checkpoint", return_value=Path(directory) / "vit.pth"), \
                 patch("skin_vit.training.jobs.prepare_uploaded_dataset", return_value=(Path(directory) / "splits", {})), \
                 patch("skin_vit.training.jobs.subprocess.Popen", side_effect=launch):
                identifier = manager.start(["upload.zip"], device="cpu")
                self.assertTrue(ready.wait(5))
                with self.assertRaisesRegex(ValueError, "Đang có"):
                    manager.start(["other.zip"])
                release.set()
                manager.thread.join(5)
            self.assertFalse(manager.thread.is_alive())
            self.assertEqual(manager.snapshot(identifier)["state"], "complete")
            command, kwargs = commands[0]
            self.assertEqual(command[:4], [sys.executable, "-m", "skin_vit", "train"])
            self.assertNotIn("--overwrite", command)
            self.assertNotIn("--smoke", command)
            self.assertNotIn("shell", kwargs)
            self.assertEqual(manager.completed_runs(), [manager.output_for(identifier)])

    def test_cancel_terminates_worker_and_never_offers_it_as_completed_model(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = RetrainingManager(Path(directory) / "runs")
            ready, stopped = threading.Event(), threading.Event()
            process = Mock(pid=123)
            process.poll.return_value = None
            process.terminate.side_effect = stopped.set

            def wait():
                ready.set()
                stopped.wait(5)
                return -1

            process.wait.side_effect = wait
            with patch.object(manager, "_checkpoint", return_value=Path(directory) / "vit.pth"), \
                 patch("skin_vit.training.jobs.prepare_uploaded_dataset", return_value=(Path(directory) / "splits", {})), \
                 patch("skin_vit.training.jobs.subprocess.Popen", return_value=process), \
                 patch("skin_vit.training.jobs.subprocess.run", side_effect=lambda *args, **kwargs: stopped.set()) as kill_tree:
                identifier = manager.start(["upload.zip"])
                self.assertTrue(ready.wait(5))
                manager.cancel(identifier)
                manager.thread.join(5)
            if sys.platform == "win32":
                self.assertEqual(kill_tree.call_args.args[0], ["taskkill", "/PID", "123", "/T", "/F"])
            else:
                process.terminate.assert_called_once()
            self.assertEqual(manager.snapshot(identifier)["state"], "cancelled")
            self.assertEqual(manager.completed_runs(), [])

    def test_bad_data_is_reported_without_starting_training(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = RetrainingManager(Path(directory) / "runs")
            with patch.object(manager, "_checkpoint", return_value=Path(directory) / "vit.pth"), \
                 patch("skin_vit.training.jobs.prepare_uploaded_dataset", side_effect=ValueError("Thiếu nhãn ảnh")), \
                 patch("skin_vit.training.jobs.subprocess.Popen") as launch:
                identifier = manager.start(["upload.zip"])
                manager.thread.join(5)
            launch.assert_not_called()
            snapshot = manager.snapshot(identifier)
            self.assertEqual(snapshot["state"], "failed")
            self.assertIn("Thiếu nhãn", snapshot["error"])


class SwitchingTests(unittest.TestCase):
    def test_switch_replaces_predictor_and_all_comparison_views(self):
        with tempfile.TemporaryDirectory() as directory:
            initial = Path(directory) / "original"
            new = Path(directory) / "runs/20261206_001122_abcd1234"
            for path in (initial, new):
                write_json(path / "manifest.json", {"complete": True, "smoke": False, "best_algorithm": "SVM"})
            write_json(new / "job.json", {"state": "complete"})
            row = {"algorithm": "SVM", "selected": True, "classifier_ms_per_image": 1.2,
                   **{f"{split}_{metric}": .75 for split, metric in [
                       ("validation", "macro_f1"), ("test", "accuracy"), ("test", "precision_macro"),
                       ("test", "recall_macro"), ("test", "macro_f1"), ("test", "weighted_f1"), ("test", "balanced_accuracy")]}}
            pd.DataFrame([row]).to_csv(new / "comparison.csv", index=False)
            evaluation = new / "evaluation/DT"
            evaluation.mkdir(parents=True)
            pd.DataFrame({"true_label": ["mel"], "mel": [8]}).to_csv(evaluation / "confusion_matrix.csv", index=False)
            write_json(evaluation / "classification_report.json", {"mel": {"precision": .8, "recall": .9, "f1-score": .85, "support": 8}})
            controller = AppController(initial, "cpu", Path(directory) / "runs")
            previous = object()
            controller.predictor = previous
            replacement = object()
            with patch("skin_vit.ui.controller.Predictor", return_value=replacement) as load:
                controller.activate(str(new))
            load.assert_called_once_with(new.resolve(), "cpu")
            self.assertIs(controller.predictor, replacement)
            self.assertEqual(controller.output, new.resolve())
            table, _, files, matrix, details = controller.result_views("DT")
            self.assertEqual(table.iloc[0]["Thuật toán"], "SVM")
            self.assertEqual(matrix.iloc[0]["mel"], 8)
            self.assertEqual(details.iloc[0]["Số ảnh"], 8)
            self.assertTrue(all(str(new.resolve()) in file for file in files))
            with patch("skin_vit.ui.controller.Predictor", side_effect=ValueError("bad hash")):
                with self.assertRaisesRegex(ValueError, "bad hash"):
                    controller.activate(str(initial))
            self.assertIs(controller.predictor, replacement)
            self.assertEqual(controller.output, new.resolve())

    def test_incomplete_or_arbitrary_run_cannot_be_activated(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = AppController(Path(directory) / "initial", "cpu", Path(directory) / "runs")
            with patch("skin_vit.ui.controller.Predictor") as load:
                with self.assertRaises(ValueError):
                    controller.activate(str(Path(directory) / "unfinished"))
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
