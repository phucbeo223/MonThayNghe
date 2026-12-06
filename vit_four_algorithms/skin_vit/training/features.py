"""Trích đặc trưng cho cả ba bộ chia bằng cùng ViT đóng băng."""

import time
import torch

from ..config import PROJECT
from ..data.features import extract_features, feature_fingerprint
from ..files import write_json
from ..models.vit import load_extractor
from .progress import report_progress


# Dung cung mot ViT dong bang de lay dac trung cho train, validation va test.
def build_features(args, output, frames, snapshot, checkpoint_hash, protocol):
    extractor, device = load_extractor(snapshot, args.device)
    protocol["device"] = device
    protocol["hardware"] = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    write_json(output / "protocol.json", protocol)
    features = {}
    extraction_started = time.perf_counter()
    for index, (split, frame) in enumerate(frames.items()):
        report_progress(output, 10 + index * 11, f"ViT đang trích đặc trưng tập {split}: {len(frame)} ảnh")
        print(f"ViT features: {split}", flush=True)
        fingerprint = feature_fingerprint(frame, checkpoint_hash)
        features[split] = extract_features(
            extractor, device, frame,
            PROJECT / "artifacts/cache" / f"{fingerprint}.npz",
            args.batch_size, args.workers,
        )
    extraction_seconds = time.perf_counter() - extraction_started
    del extractor
    if device == "cuda":
        torch.cuda.empty_cache()
    return features, extraction_seconds
