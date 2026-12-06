"""Restore exact train copies from the portable balanced dataset manifests."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from ..config import PROJECT


# Tinh ma SHA-256 cua file de kiem tra noi dung anh hoac CSV.
def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Ghep duong dan va kiem tra ket qua van nam trong thu muc du lieu goc.
def inside(root, relative):
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Dataset path escapes its root: {relative}")
    return result


# Khoi phuc cac anh sao chep con thieu trong tap train va kiem tra bo du lieu theo danh sach da luu.
def restore(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "bundle_manifest.json").read_text(encoding="utf-8"))
    hashes, source_splits, lesion_splits = {}, {}, {}
    hash_splits = {}
    summary = {}
    for split in ("train", "validation", "test"):
        path = root / "splits" / f"{split}.csv"
        if sha256(path) != manifest["split_manifest_sha256"][split]:
            raise ValueError(f"Split manifest hash mismatch: {path}")
        with path.open(encoding="utf-8", newline="") as handle:
            records = list(csv.DictReader(handle))
        if len(records) != manifest["expected_counts"][split]:
            raise ValueError(f"Wrong sample count in {split}")
        seen, sources, counts, copied = set(), set(), Counter(), 0
        for index, row in enumerate(records):
            image_id, source_id, label, lesion = (row[key] for key in ("image_id", "source_image_id", "dx", "lesion_id"))
            if image_id in seen or row["split"] != split:
                raise ValueError("Duplicate sample ID or inconsistent split")
            seen.add(image_id)
            if source_id in source_splits and source_splits[source_id] != (split, label, lesion):
                raise ValueError("Source image overlaps splits or has inconsistent labels")
            source_splits[source_id] = (split, label, lesion)
            if lesion in lesion_splits and lesion_splits[lesion] != split:
                raise ValueError("Lesion overlaps splits")
            lesion_splits[lesion] = split
            source = inside(root, f"{split}/{label}/{source_id}.jpg")
            destination = inside(root, row["relative_image_path"])
            expected_destination = inside(root, f"{split}/{label}/{image_id}.jpg")
            if destination != expected_destination:
                raise ValueError("Image filename/class differs from split manifest")
            if source not in hashes:
                hashes[source] = sha256(source)
            if hashes[source] != row["sha256"]:
                raise ValueError(f"Source image hash mismatch: {source}")
            previous = hash_splits.setdefault(row["sha256"], split)
            if previous != split:
                raise ValueError("Image bytes overlap different splits")
            if not destination.exists():
                if split != "train" or row["is_duplicate"] != "1":
                    raise FileNotFoundError(f"Missing original image: {destination}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                copied += 1
            if destination not in hashes:
                hashes[destination] = sha256(destination)
            if hashes[destination] != row["sha256"]:
                raise ValueError(f"Image hash mismatch: {destination}")
            sources.add(source_id)
            counts[label] += 1
            if (index + 1) % 2000 == 0:
                print(f"{split}: verified {index + 1}/{len(records)} samples", flush=True)
        if len(sources) != manifest["unique_images"][split]:
            raise ValueError(f"Wrong unique-image count in {split}")
        if split == "train" and max(counts.values()) - min(counts.values()) > 1:
            raise ValueError("Restored train is not balanced")
        summary[split] = {"samples": len(records), "unique_images": len(sources), "copies_restored": copied, "class_counts": dict(sorted(counts.items()))}
        print(f"{split}: {len(records)} samples, {len(sources)} unique images, verified", flush=True)
    summary["all_image_hashes_verified"] = True
    summary["source_lesion_and_content_splits_disjoint"] = True
    (root / "restoration_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# Doc duong dan bo du lieu va chay khoi phuc anh.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT.parent / "data/2")
    args = parser.parse_args()
    restore(args.dataset_root)
