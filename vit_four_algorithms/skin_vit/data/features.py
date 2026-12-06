"""Trích xuất vector CLS 768 chiều và lưu cache theo dữ liệu."""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from ..config import FEATURE_VERSION
from .images import ImageRows


# Tao khoa cache tu checkpoint, phien ban xu ly va thong tin tung anh theo thu tu.
def feature_fingerprint(frame: pd.DataFrame, checkpoint_hash: str) -> str:
    digest = hashlib.sha256((FEATURE_VERSION + checkpoint_hash).encode())
    for row in frame.itertuples():
        stat = Path(row.image_path).stat()
        digest.update(
            f"{row.image_id}|{row.lesion_id}|{row.dx}|{row.image_path}|"
            f"{stat.st_size}|{stat.st_mtime_ns}\n".encode()
        )
    return digest.hexdigest()


# Doc cache hop le hoac dung ViT trich va luu ma tran dac trung 768 chieu cho cac anh.
def extract_features(model, device, frame, destination, batch_size=16, workers=0):
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as saved:
            features = saved["features"]
            if not np.array_equal(saved["image_ids"], frame.image_id.to_numpy(dtype=str)):
                raise ValueError("Feature cache row order mismatch")
        if features.shape != (len(frame), 768) or not np.isfinite(features).all():
            raise ValueError("Invalid feature cache")
        print(f"  Cache: {len(features)} images", flush=True)
        return features
    loader = torch.utils.data.DataLoader(
        ImageRows(frame), batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=device == "cuda",
    )
    batches = []
    with torch.inference_mode():
        for index, images in enumerate(loader):
            features = model(images.to(device, non_blocking=True)).float().cpu().numpy()
            batches.append(features)
            if (index + 1) % 25 == 0 or index + 1 == len(loader):
                print(f"  Extracted {min((index + 1) * batch_size, len(frame))}/{len(frame)}", flush=True)
    features = np.concatenate(batches)
    if features.shape != (len(frame), 768) or not np.isfinite(features).all():
        raise ValueError("Invalid ViT features")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary, features=features, image_ids=frame.image_id.to_numpy(dtype=str)
    )
    temporary.replace(destination)
    return features
