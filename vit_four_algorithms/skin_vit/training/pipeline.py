"""Điều phối các bước huấn luyện và lưu kết quả hoàn tất."""

import os
import traceback
from datetime import datetime, timezone
import pandas as pd

from ..config import ALGORITHMS, LABELS
from ..evaluation.plots import comparison_plot
from ..evaluation.reports import write_report
from ..files import sha256_file, write_json
from .prepare import prepare_training
from .features import build_features
from .search import search_classifiers
from .evaluate import evaluate_selected


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists() and not args.overwrite:
        raise FileExistsError(f"Completed run exists: {output}. Choose another --output or use --overwrite.")
    # Never expose an old completed manifest while overwriting classifier files.
    (output / "manifest.json").unlink(missing_ok=True)
    write_json(output / "status.json", {"status": "running", "smoke": args.smoke})
    try:
        execute(args, output)
    except Exception:
        write_json(output / "status.json", {"status": "failed", "error": traceback.format_exc()})
        raise


def execute(args, output):
    frames, snapshot, checkpoint_hash, protocol = prepare_training(args, output)
    features, extraction_seconds = build_features(
        args, output, frames, snapshot, checkpoint_hash, protocol,
    )
    targets = {split: frame.dx.to_numpy() for split, frame in frames.items()}
    selected, search_rows, winner = search_classifiers(args, output, features, targets)
    frame = evaluate_selected(args, output, frames, features, targets, selected, winner)
    frame.to_csv(output / "comparison.csv", index=False)
    comparison_plot(frame, output / "comparison.png")
    write_report(frame, output, winner)
    pd.DataFrame(search_rows).to_csv(output / "search_results.csv", index=False)
    write_json(output / "manifest.json", {
        "complete": True, "smoke": args.smoke, "best_algorithm": winner,
        "labels": LABELS, "checkpoint": (
            os.path.relpath(snapshot, output) if snapshot.drive == output.drive else str(snapshot)
        ),
        "checkpoint_sha256": checkpoint_hash,
        "model_sha256": {name: sha256_file(output / "models" / f"{name}.joblib") for name in ALGORITHMS},
        "feature_extraction_seconds": extraction_seconds,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })
    write_json(output / "status.json", {"status": "complete", "best_algorithm": winner, "smoke": args.smoke})
    print(frame[["algorithm", "validation_macro_f1", "test_accuracy", "test_macro_f1"]].to_string(index=False), flush=True)
    print(f"Selected: {winner}. Artifacts: {output}", flush=True)
