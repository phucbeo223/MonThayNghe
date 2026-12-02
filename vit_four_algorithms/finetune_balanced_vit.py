"""Fine-tune the saved seven-class ViT on balanced train with validation early stopping."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from core import (
    ARCHITECTURE, DEFAULT_CHECKPOINT, ImageRows, LABELS, PROJECT,
    load_splits, metrics, sha256_file, write_json,
)


class LabeledImages(ImageRows):
    def __init__(self, frame):
        super().__init__(frame)
        self.targets = [LABELS.index(label) for label in frame.dx]

    def __getitem__(self, index):
        return super().__getitem__(index), self.targets[index]


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    logits, targets = [], []
    loss_sum = 0.0
    for images, labels in loader:
        output = model(images.to(device, non_blocking=True)).float()
        loss_sum += nn.functional.cross_entropy(
            output, labels.to(device), reduction="sum"
        ).item()
        logits.append(output.cpu().numpy())
        targets.extend(labels.tolist())
    logits = np.concatenate(logits)
    actual = np.asarray(LABELS)[targets]
    prediction = np.asarray(LABELS)[logits.argmax(axis=1)]
    return {**metrics(actual, prediction), "loss": loss_sum / len(actual)}, prediction, logits


def save_weights(model, path):
    temporary = path.with_suffix(".tmp.pth")
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(path)


def run(args):
    import timm

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def status(**values):
        values.update(updated_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - started)
        write_json(output / "status.json", values)

    try:
        status(status="preparing")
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
            "preprocessing": "Same RGB 224x224 and ImageNet normalization as core.py; no new augmentation or resampling",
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
        print(f"GPU: {protocol['hardware']}. Trainable: {trainable:,}/{total:,}. Frozen: 0.", flush=True)
        print(f"Max epochs={args.epochs}, patience={args.patience}, min_delta={args.min_delta}, effective batch={protocol['effective_batch_size']}", flush=True)
        status(status="baseline_validation", epoch=0)
        baseline, _, _ = evaluate(model, loaders["validation"], device)
        best_score = reference = baseline["macro_f1"]
        best_epoch, stale = 0, 0
        best_path = output / "best_model.pth"
        save_weights(model, best_path)
        write_json(output / "baseline_validation.json", baseline)
        print(f"Epoch 0 validation: Accuracy={baseline['accuracy']:.4%}, Macro-F1={best_score:.4%}", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, foreach=False)
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=1024)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        history = []
        # Verify that the first optimizer update really changes the backbone and head.
        probes = {name: parameter for name, parameter in model.named_parameters() if name in ("blocks.0.attn.qkv.weight", "head.weight")}
        before_update = {name: parameter.detach().cpu().clone() for name, parameter in probes.items()}
        checked_update = False
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum, updates = 0.0, 0
            for step, (images, targets) in enumerate(loaders["train"]):
                group_start = (step // args.accumulation) * args.accumulation * args.batch_size
                group_size = min(args.accumulation * args.batch_size, len(frames["train"]) - group_start)
                with torch.autocast("cuda", dtype=dtype):
                    logits = model(images.to(device, non_blocking=True))
                    loss = nn.functional.cross_entropy(logits.float(), targets.to(device), reduction="sum")
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite train loss")
                scaler.scale(loss / group_size).backward()
                loss_sum += loss.item()
                if (step + 1) % args.accumulation == 0 or step + 1 == len(loaders["train"]):
                    scaler.unscale_(optimizer)
                    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if not torch.isfinite(norm):
                        raise FloatingPointError("Non-finite gradient norm")
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        updates += 1
                    optimizer.zero_grad(set_to_none=True)
                    if updates and not checked_update:
                        changes = {name: float((parameter.detach().cpu() - before_update[name]).abs().max()) for name, parameter in probes.items()}
                        if not changes or any(value == 0 for value in changes.values()):
                            raise RuntimeError(f"Expected real backbone/head updates: {changes}")
                        write_json(output / "verified_first_update.json", changes)
                        print(f"Verified real backbone/head update: {changes}", flush=True)
                        checked_update = True
                        del before_update
                if (step + 1) % 50 == 0 or step + 1 == len(loaders["train"]):
                    seen = min((step + 1) * args.batch_size, len(frames["train"]))
                    status(status="training", epoch=epoch, max_epochs=args.epochs, samples_seen=seen,
                           train_samples=len(frames["train"]), train_loss=loss_sum / seen,
                           best_epoch=best_epoch, best_validation_macro_f1=best_score, stale_epochs=stale)
                    print(f"Epoch {epoch}/{args.epochs}: {seen}/{len(frames['train'])}, loss={loss_sum / seen:.5f}", flush=True)
            if updates == 0:
                raise RuntimeError("No optimizer update completed")
            status(status="validation", epoch=epoch, best_epoch=best_epoch, best_validation_macro_f1=best_score)
            val, _, _ = evaluate(model, loaders["validation"], device)
            if val["macro_f1"] > best_score:
                best_score, best_epoch = val["macro_f1"], epoch
                save_weights(model, best_path)
            if val["macro_f1"] > reference + args.min_delta:
                reference, stale = val["macro_f1"], 0
            else:
                stale += 1
            history.append({"epoch": epoch, "train_loss": loss_sum / len(frames["train"]),
                            **{f"validation_{key}": value for key, value in val.items()},
                            "learning_rate": optimizer.param_groups[0]["lr"], "optimizer_updates": updates,
                            "epoch_seconds": time.perf_counter() - epoch_started, "stale_epochs": stale})
            pd.DataFrame(history).to_csv(output / "history.csv", index=False)
            write_json(output / "selection.json", {"best_epoch": best_epoch, "best_validation_macro_f1": best_score})
            print(f"Epoch {epoch}: train_loss={history[-1]['train_loss']:.5f}, val Macro-F1={val['macro_f1']:.4%}, best={best_score:.4%} @ {best_epoch}, patience={stale}/{args.patience}", flush=True)
            scheduler.step()
            if stale >= args.patience:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break
        # Selection is now fixed; release optimizer memory and assess the selected checkpoint.
        del optimizer, scaler, scheduler
        torch.cuda.empty_cache()
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True), strict=True)
        status(status="final_test", best_epoch=best_epoch, completed_epochs=len(history))
        test, prediction, logits = evaluate(model, loaders["test"], device)
        pred = frames["test"][["image_id", "lesion_id", "dx"]].copy()
        pred["prediction"] = prediction
        for index, label in enumerate(LABELS):
            pred[f"logit_{label}"] = logits[:, index]
        pred.to_csv(output / "predictions.csv", index=False)
        report = classification_report(frames["test"].dx, prediction, labels=LABELS, output_dict=True, zero_division=0)
        write_json(output / "classification_report.json", report)
        matrix = confusion_matrix(frames["test"].dx, prediction, labels=LABELS)
        pd.DataFrame(matrix, index=pd.Index(LABELS, name="true_label"), columns=LABELS).to_csv(output / "confusion_matrix.csv")
        if sha256_file(args.checkpoint) != checkpoint_hash:
            raise RuntimeError("The source checkpoint changed during this experiment")
        result = {"complete": True, "completed_epochs": len(history), "maximum_epochs": args.epochs,
                  "early_stopped": len(history) < args.epochs, "best_epoch": best_epoch,
                  "baseline_validation": baseline, "best_validation_macro_f1": best_score,
                  "test": test, "best_checkpoint_sha256": sha256_file(best_path),
                  "trainable_parameters": trainable, "elapsed_seconds": time.perf_counter() - started}
        write_json(output / "result.json", result)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        axes[0].plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="Train")
        axes[0].plot([0] + [row["epoch"] for row in history], [baseline["loss"]] + [row["validation_loss"] for row in history], label="Validation")
        axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss")
        axes[0].legend()
        axes[1].plot([0] + [row["epoch"] for row in history], [baseline["macro_f1"] * 100] + [row["validation_macro_f1"] * 100 for row in history])
        axes[1].axvline(best_epoch, color="green", linestyle="--", label="Selected epoch")
        axes[1].set(xlabel="Epoch", ylabel="Validation Macro-F1 (%)")
        axes[1].legend()
        fig.savefig(output / "training_curves.png", dpi=160)
        plt.close(fig)
        status(status="complete", **result)
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as error:
        status(status="failed", error=f"{type(error).__name__}: {error}")
        raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--splits", type=Path, default=PROJECT.parent / "data/2/splits")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.accumulation) < 1 or args.min_delta < 0:
        parser.error("Epochs, patience and batch sizes must be positive; min-delta must be nonnegative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    return args


if __name__ == "__main__":
    if hasattr(ctypes, "windll"):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        run(parse_args())
    finally:
        if hasattr(ctypes, "windll"):
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
