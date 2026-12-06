"""Chuẩn bị bộ chia, snapshot checkpoint và protocol thí nghiệm."""

import importlib.metadata
import json
import shutil
from datetime import datetime, timezone
import numpy as np
import torch

from ..config import ARCHITECTURE, FEATURE_VERSION, LABELS, PROJECT
from ..data.splits import load_splits
from ..files import sha256_file, write_json


# Dat seed, luu ban sao checkpoint, doc cac tap du lieu va ghi thong tin thi nghiem.
def prepare_training(args, output):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    checkpoint_hash = sha256_file(args.checkpoint)
    # Content-addressed local snapshot keeps this project independent of old results.
    snapshot = PROJECT / "assets" / f"vit_b16_{checkpoint_hash[:16]}.pth"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if not snapshot.exists() or sha256_file(snapshot) != checkpoint_hash:
        temporary = snapshot.with_suffix(".tmp")
        shutil.copy2(args.checkpoint, temporary)
        temporary.replace(snapshot)
    frames = load_splits(args.splits.resolve())
    supplied_counts = frames["train"].dx.value_counts()
    if args.balanced and supplied_counts.max() - supplied_counts.min() > 1:
        raise ValueError("--balanced requires train class counts to differ by at most one")
    if args.smoke:
        frames = {
            split: frame.groupby("dx", group_keys=False).sample(
                n=12 if split == "train" else 4, random_state=args.seed
            ).reset_index(drop=True)
            for split, frame in frames.items()
        }
    train_counts = frames["train"].dx.value_counts()
    source_ids = frames["train"].get("source_image_id", frames["train"].image_id)
    distribution = {
        "balanced": bool(train_counts.max() - train_counts.min() <= 1),
        "method": "Prebalanced input manifest: majority undersampling and exact-copy oversampling" if source_ids.duplicated().any() else "Original supplied manifest; no resampling",
        "train_unique_source_images": int(source_ids.nunique()),
        "train_duplicate_samples": int(source_ids.duplicated().sum()),
        "additional_resampling_in_classifier_training": False,
    }
    for split, frame in frames.items():
        (output / "splits").mkdir(exist_ok=True)
        frame.to_csv(output / "splits" / f"{split}.csv", index=False)
    print("Split sizes:", {name: len(frame) for name, frame in frames.items()}, flush=True)
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "smoke": args.smoke, "seed": args.seed,
        "architecture": ARCHITECTURE, "feature_version": FEATURE_VERSION,
        "checkpoint_source": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "labels": LABELS, "feature_dimension": 768,
        "feature_extractor": "Frozen ViT-B/16; CLS feature before the original classifier; FP32",
        "split_source": str(args.splits.resolve()),
        "source_split_sha256": {split: sha256_file(args.splits / f"{split}.csv") for split in frames},
        "split_counts": {split: len(frame) for split, frame in frames.items()},
        "class_counts": {split: frame.dx.value_counts().to_dict() for split, frame in frames.items()},
        "training_distribution": distribution,
        "selection": "Highest validation Macro-F1; ties keep the first candidate/algorithm. Test is never used for selection.",
        "preprocessing": "Same 768 features; independent StandardScaler fit only on supplied train for each pipeline; no additional resampling",
        "search": "3 configurations per algorithm (1 in smoke); all classifiers fitted on train only",
        "extractor_provenance": "Reuse of a previously trained HAM10000 ViT checkpoint; not a new independent or nested-CV estimate. Preserve its original lesion-separated holdouts.",
        "limitations": "Existing internal test split, not an external clinical validation; no patient_id available.",
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "timm", "scikit-learn", "numpy", "pandas", "gradio")},
    }
    uploaded_source = args.splits.parent / "dataset.json"
    if uploaded_source.is_file():
        dataset = json.loads(uploaded_source.read_text(encoding="utf-8"))
        protocol["dataset_source"] = dataset
        protocol["extractor_provenance"] = "Previously learned frozen ViT checkpoint; newly fitted classifiers on user-supplied labeled images. Independence from the checkpoint pretraining data is not established."
        protocol["limitations"] = (
            "User-supplied labels; not an external clinical validation. Grouping: " + dataset["grouping"]
        )
    write_json(output / "protocol.json", protocol)
    return frames, snapshot, checkpoint_hash, protocol
