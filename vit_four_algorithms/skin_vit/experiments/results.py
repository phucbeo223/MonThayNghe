"""Đánh giá checkpoint được chọn trên test và xuất kết quả fine-tuning."""

import time
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from ..config import LABELS
from ..files import sha256_file, write_json
from .evaluation import evaluate


# Nap checkpoint tot nhat, danh gia tren test va luu ket qua cung bieu do huan luyen.
def finish_finetuning(args, output, model, device, frames, loaders, checkpoint_hash, trainable, started, best_path, best_epoch, best_score, baseline, history, status):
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
    return result
