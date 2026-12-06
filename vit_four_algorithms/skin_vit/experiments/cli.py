"""Fine-tune the saved seven-class ViT on balanced train with validation early stopping."""

import argparse
import ctypes
import math
from pathlib import Path

from ..config import DEFAULT_CHECKPOINT, PROJECT
from .finetune import run


# Doc tham so fine-tuning nhu so epoch, toc do hoc va so buoc tich luy gradient.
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


# Khoi dong thi nghiem fine-tuning ViT voi cac tham so da doc.
def main():
    if hasattr(ctypes, "windll"):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        run(parse_args())
    finally:
        if hasattr(ctypes, "windll"):
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
