"""Verify data/2 and reuse byte-identical images' existing frozen ViT features."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import DEFAULT_OUTPUT, DEFAULT_SPLITS, FEATURE_VERSION, PROJECT
from ..files import sha256_file, write_json
from .features import feature_fingerprint
from .splits import load_splits


# Kiem tra anh nguon va anh sao chep, sau do dung lai dung vector ViT cho tung mau can bang.
def prepare_cache():
    manifest = json.loads((DEFAULT_OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((DEFAULT_OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    if manifest.get("smoke") or not manifest.get("complete") or protocol["feature_version"] != FEATURE_VERSION:
        raise ValueError("A completed original full run with matching feature settings is required")
    checkpoint = (DEFAULT_OUTPUT / manifest["checkpoint"]).resolve()
    checkpoint_hash = sha256_file(checkpoint)
    if checkpoint_hash != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    original = load_splits(DEFAULT_SPLITS)
    balanced = load_splits(PROJECT.parent / "data/2/splits")
    original_hashes = {}
    audit = {"checkpoint_sha256": checkpoint_hash, "feature_version": FEATURE_VERSION, "splits": {}}
    for split, frame in balanced.items():
        reference = original[split]
        if sha256_file(DEFAULT_SPLITS / f"{split}.csv") != protocol["source_split_sha256"][split]:
            raise ValueError("Original split changed since feature extraction")
        indices = {row.image_id: index for index, row in enumerate(reference.itertuples())}
        lookup = reference.set_index("image_id")
        if split != "train" and set(frame.source_image_id) != set(reference.image_id):
            raise ValueError(f"{split}: held-out membership changed")
        cached = PROJECT / "artifacts/cache" / f"{feature_fingerprint(reference, checkpoint_hash)}.npz"
        with np.load(cached, allow_pickle=False) as saved:
            features = saved["features"]
            if not np.array_equal(saved["image_ids"], reference.image_id.to_numpy(dtype=str)):
                raise ValueError("Original feature cache row order mismatch")
            if features.shape != (len(reference), 768) or not np.isfinite(features).all():
                raise ValueError("Invalid original feature cache")
        mapped = []
        for index, row in enumerate(frame.itertuples()):
            if row.source_image_id not in indices:
                raise ValueError(f"{split}: source image is outside its original split")
            source = lookup.loc[row.source_image_id]
            if source.dx != row.dx or source.lesion_id != row.lesion_id:
                raise ValueError("Copied image label/lesion differs from its source")
            source_path = Path(source.image_path)
            if source_path not in original_hashes:
                original_hashes[source_path] = sha256_file(source_path)
            digest = sha256_file(Path(row.image_path))
            if digest != row.sha256 or digest != original_hashes[source_path]:
                raise ValueError(f"Image content changed: {row.image_path}")
            mapped.append(indices[row.source_image_id])
            if (index + 1) % 2000 == 0:
                print(f"{split}: verified image hashes {index + 1}/{len(frame)}", flush=True)
        destination = PROJECT / "artifacts/cache" / f"{feature_fingerprint(frame, checkpoint_hash)}.npz"
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, features=features[np.asarray(mapped)], image_ids=frame.image_id.to_numpy(dtype=str))
        temporary.replace(destination)
        audit["splits"][split] = {
            "samples": len(frame), "unique_source_images": int(frame.source_image_id.nunique()),
            "class_counts": frame.dx.value_counts().sort_index().to_dict(),
            "all_copy_bytes_match_originals": True,
            "held_out_membership_preserved": split != "train",
            "cache": str(destination),
        }
        print(f"{split}: verified and cached {len(frame)} samples", flush=True)
    write_json(PROJECT / "artifacts/balanced_cache_verification.json", audit)
    print("Verified balanced data and reused frozen ViT features without re-extracting images.", flush=True)


# Chay lenh cache de chuan bi dac trung cho bo du lieu can bang.
def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare_cache()
