import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skin_vit.data.restore import restore, sha256


class BalancedRestoreTests(unittest.TestCase):
    def build_dataset(self, root, traversal=False):
        (root / "splits").mkdir()
        manifest = {"expected_counts": {}, "unique_images": {}, "split_manifest_sha256": {}}
        for split, image_id in (("train", "a"), ("validation", "b"), ("test", "c")):
            source = root / split / "nv" / f"{image_id}.jpg"
            source.parent.mkdir(parents=True)
            source.write_bytes(f"image-{image_id}".encode())
            row = {"image_id": image_id, "source_image_id": image_id, "dx": "nv", "lesion_id": f"lesion-{image_id}", "split": split, "relative_image_path": f"{split}/nv/{image_id}.jpg", "is_duplicate": "0", "sha256": sha256(source)}
            records = [row]
            if split == "train":
                copy = dict(row, image_id="a__copy001", is_duplicate="1", relative_image_path="../../escape.jpg" if traversal else "train/nv/a__copy001.jpg")
                records.append(copy)
            path = root / "splits" / f"{split}.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(records)
            manifest["expected_counts"][split] = len(records)
            manifest["unique_images"][split] = 1
            manifest["split_manifest_sha256"][split] = sha256(path)
        (root / "bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_restore_creates_exact_copies_and_is_repeatable(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build_dataset(root)
            first = restore(root)
            self.assertEqual(first["train"]["copies_restored"], 1)
            self.assertEqual((root / "train/nv/a.jpg").read_bytes(), (root / "train/nv/a__copy001.jpg").read_bytes())
            second = restore(root)
            self.assertEqual(second["train"]["copies_restored"], 0)

    def test_restore_rejects_path_outside_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build_dataset(root, traversal=True)
            with self.assertRaisesRegex(ValueError, "escapes its root"):
                restore(root)

    def test_restore_rejects_changed_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build_dataset(root)
            with (root / "splits/train.csv").open("a", encoding="utf-8") as handle:
                handle.write("tampered\n")
            with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                restore(root)
