"""Train four classifiers on the same frozen ViT features; choose by validation."""

import argparse
from pathlib import Path

from ..config import DEFAULT_CHECKPOINT, DEFAULT_OUTPUT, DEFAULT_SPLITS, PROJECT


# Doc tham so dong lenh cho luot huan luyen bon bo phan loai.
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Small integration check, never deploys to the full UI")
    parser.add_argument("--balanced", action="store_true", help="Use prebalanced data/2 train; preserve original held-out sets; save a separate run")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.threads < 1:
        parser.error("batch-size/threads must be positive; workers must be nonnegative")
    args.splits = args.splits or (PROJECT.parent / "data/2/splits" if args.balanced else DEFAULT_SPLITS)
    default_name = "balanced_smoke" if args.smoke else "balanced"
    args.output = args.output or (PROJECT / "artifacts" / default_name if args.balanced else PROJECT / "artifacts/smoke" if args.smoke else DEFAULT_OUTPUT)
    return args


# Khoi dong luot huan luyen voi cac tham so da doc.
def main():
    from .pipeline import run

    run(parse_args())
