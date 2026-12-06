"""Kiểm tra dữ liệu cân bằng và chuẩn bị ViT cho full fine-tuning."""

import json
import random
import numpy as np
import torch
import timm
from torch.utils.data import DataLoader

from ..config import ARCHITECTURE, LABELS, PROJECT
from ..data.splits import load_splits
from ..files import sha256_file, write_json
from .evaluation import LabeledImages
from datetime import datetime, timezone
from pathlib import Path


# Kiem tra du lieu, tao bo nap anh va mo gradient cho toan bo ViT de huan luyen tiep.
def prepare_finetuning(args, output):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this full ViT fine-tuning experiment")
    device = torch.device("cuda")
    frames = load_splits(args.splits.resolve())
    train_counts = frames["train"].dx.value_counts()
    if train_counts.max() - train_counts.min() > 1:
        raise ValueError("Expected the balanced train split")
    previous = json.loads((PROJECT / "artifacts/balanced/protocol.json").read_text(encoding="utf-8"))
    for split, frame in frames.items():
        if sha256_file(args.splits / f"{split}.csv") != previous["source_split_sha256"][split]:
            raise ValueError(f"Changed source manifest: {split}")
        print(f"Checking {split}: {len(frame)} image hashes", flush=True)
        for row in frame.itertuples():
            if sha256_file(Path(row.image_path)) != row.sha256:
                raise ValueError(f"Changed source image: {row.image_id}")
    checkpoint_hash = sha256_file(args.checkpoint)
    if checkpoint_hash != previous["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the frozen-classifier experiment")
    model = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=len(LABELS))
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.requires_grad_(True)
    model.set_grad_checkpointing(True)
    model.to(device)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if trainable != total:
        raise ValueError("Full fine-tuning requires every ViT/head parameter to be trainable")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    protocol = {
        **vars(args), "output": str(output), "splits": str(args.splits.resolve()),
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "architecture": ARCHITECTURE, "labels": LABELS,
        "experiment": "Full ViT-B/16 and existing seven-class linear head fine-tuning; independent of the frozen ViT + DT/kNN/SVM/MLP experiment",
        "total_parameters": total, "trainable_parameters": trainable, "frozen_parameters": total - trainable,
        "split_counts": {name: len(frame) for name, frame in frames.items()},
        "train_class_counts": train_counts.to_dict(),
        "unique_train_source_images": int(frames["train"].source_image_id.nunique()),
        "preprocessing": "Same RGB 224x224 and ImageNet normalization as skin_vit/data/images.py; no new augmentation or resampling",
        "optimizer": "AdamW", "effective_batch_size": args.batch_size * args.accumulation,
        "mixed_precision": str(dtype), "gradient_checkpointing": True,
        "selection": "Highest validation Macro-F1 including epoch 0; test is evaluated only after selection",
        "early_stopping": "Stop after patience epochs without validation Macro-F1 exceeding the last significant reference by min_delta; always save the highest validation score",
        "hardware": torch.cuda.get_device_name(), "seed": args.seed,
        "source_image_hashes_verified": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "protocol.json", protocol)
    loaders = {
        split: DataLoader(
            LabeledImages(frame), batch_size=args.batch_size,
            shuffle=split == "train", num_workers=0, pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed),
        ) for split, frame in frames.items()
    }
    return model, device, frames, loaders, protocol, checkpoint_hash, dtype, trainable
