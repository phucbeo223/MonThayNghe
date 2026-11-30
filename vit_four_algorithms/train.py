"""Train four classifiers on the same frozen ViT features; choose by validation."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from core import (
    ALGORITHMS, ARCHITECTURE, DEFAULT_CHECKPOINT, DEFAULT_OUTPUT, DEFAULT_SPLITS,
    FEATURE_VERSION, LABELS, PROJECT, candidates, extract_features,
    feature_fingerprint, load_extractor, load_splits, metrics, model_scores,
    sha256_file, write_json,
)
from reporting import write_report


def comparison_plot(frame, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positions = np.arange(len(frame))
    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    axis.bar(positions - 0.18, frame.validation_macro_f1 * 100, width=0.36, label="Validation", color="#0284c7")
    axis.bar(positions + 0.18, frame.test_macro_f1 * 100, width=0.36, label="Test", color="#0d9488")
    axis.set(xticks=positions, xticklabels=frame.algorithm, ylabel="Macro-F1 (%)", ylim=(0, 100), title="DT / kNN / SVM / ANN — shared frozen ViT features")
    axis.legend()
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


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
    write_json(output / "protocol.json", protocol)
    extractor, device = load_extractor(snapshot, args.device)
    protocol["device"] = device
    protocol["hardware"] = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    write_json(output / "protocol.json", protocol)
    features = {}
    extraction_started = time.perf_counter()
    for split, frame in frames.items():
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
    targets = {split: frame.dx.to_numpy() for split, frame in frames.items()}
    (output / "models").mkdir(exist_ok=True)
    selected = {}
    search_rows = []
    for algorithm in ALGORITHMS:
        best_score = -1.0
        for config, pipeline in candidates(algorithm, args.seed, args.smoke):
            print(f"Training {algorithm}: {config}", flush=True)
            started = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                with threadpool_limits(limits=args.threads):
                    pipeline.fit(features["train"], targets["train"])
                    prediction = pipeline.predict(features["validation"])
            fit_seconds = time.perf_counter() - started
            score = metrics(targets["validation"], prediction)
            warning_messages = [str(warning.message) for warning in caught]
            search_rows.append({
                "algorithm": algorithm, "config": json.dumps(config),
                "validation_macro_f1": score["macro_f1"],
                "fit_and_validation_seconds": fit_seconds,
                "warnings": " | ".join(warning_messages),
            })
            print(f"  validation Macro-F1={score['macro_f1']:.4f} ({fit_seconds:.1f}s)", flush=True)
            if score["macro_f1"] > best_score:
                best_score = score["macro_f1"]
                selected[algorithm] = {
                    "pipeline": pipeline, "config": config, "validation": score,
                    "fit_and_validation_seconds": fit_seconds, "warnings": warning_messages,
                }
        joblib.dump(selected[algorithm]["pipeline"], output / "models" / f"{algorithm}.joblib", compress=3)
    # Winner is fixed BEFORE evaluating any test labels.
    winner = max(ALGORITHMS, key=lambda name: selected[name]["validation"]["macro_f1"])
    write_json(output / "selection.json", {
        "best_algorithm": winner, "criterion": "validation Macro-F1",
        "validation_macro_f1": selected[winner]["validation"]["macro_f1"],
    })
    comparison = []
    for algorithm, item in selected.items():
        pipeline = item.pop("pipeline")
        with threadpool_limits(limits=args.threads):
            pipeline.predict(features["test"][:1])  # Warm up classifier timing.
            started = time.perf_counter()
            prediction = pipeline.predict(features["test"])
            predict_ms = (time.perf_counter() - started) * 1000 / len(prediction)
            scores, score_meaning = model_scores(pipeline, features["test"])
        test_metrics = metrics(targets["test"], prediction)
        destination = output / "evaluation" / algorithm
        destination.mkdir(parents=True, exist_ok=True)
        item.update(test=test_metrics, classifier_ms_per_image=predict_ms)
        write_json(destination / "metrics.json", item)
        write_json(destination / "classification_report.json", classification_report(
            targets["test"], prediction, labels=LABELS, output_dict=True, zero_division=0
        ))
        pd.DataFrame(
            confusion_matrix(targets["test"], prediction, labels=LABELS),
            index=pd.Index(LABELS, name="true_label"), columns=LABELS,
        ).to_csv(destination / "confusion_matrix.csv")
        predicted = frames["test"][["image_id", "lesion_id", "dx"]].copy()
        predicted["prediction"] = prediction
        for index, label in enumerate(LABELS):
            predicted[f"score_{label}"] = scores[:, index]
        predicted.to_csv(destination / "predictions.csv", index=False)
        write_json(destination / "scores.json", {"meaning": score_meaning, "labels": LABELS})
        comparison.append({
            "algorithm": algorithm, "selected": algorithm == winner,
            "validation_macro_f1": item["validation"]["macro_f1"],
            **{f"test_{name}": value for name, value in test_metrics.items()},
            "fit_and_validation_seconds": item["fit_and_validation_seconds"],
            "classifier_ms_per_image": predict_ms,
            "config": json.dumps(item["config"]),
        })
    frame = pd.DataFrame(comparison)
    frame.to_csv(output / "comparison.csv", index=False)
    comparison_plot(frame, output / "comparison.png")
    write_report(frame, output, winner)
    pd.DataFrame(search_rows).to_csv(output / "search_results.csv", index=False)
    write_json(output / "manifest.json", {
        "complete": True, "smoke": args.smoke, "best_algorithm": winner,
        "labels": LABELS, "checkpoint": os.path.relpath(snapshot, output),
        "checkpoint_sha256": checkpoint_hash,
        "model_sha256": {name: sha256_file(output / "models" / f"{name}.joblib") for name in ALGORITHMS},
        "feature_extraction_seconds": extraction_seconds,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })
    write_json(output / "status.json", {"status": "complete", "best_algorithm": winner, "smoke": args.smoke})
    print(frame[["algorithm", "validation_macro_f1", "test_accuracy", "test_macro_f1"]].to_string(index=False), flush=True)
    print(f"Selected: {winner}. Artifacts: {output}", flush=True)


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


if __name__ == "__main__":
    run(parse_args())
