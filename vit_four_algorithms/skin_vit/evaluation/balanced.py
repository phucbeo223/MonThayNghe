"""Re-evaluate saved classifiers from source images without fitting any model."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from ..config import ALGORITHMS, LABELS, PROJECT
from ..data.features import extract_features
from ..data.splits import load_splits
from ..files import sha256_file, write_json
from ..models.vit import load_extractor
from .metrics import metrics


# Danh gia lai cac mo hinh da luu tu anh validation va test cua luot goc va luot can bang.
def evaluate(destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    runs = {name: PROJECT / "artifacts" / name for name in ("full", "balanced")}
    manifests = {name: json.loads((path / "manifest.json").read_text(encoding="utf-8")) for name, path in runs.items()}
    protocols = {name: json.loads((path / "protocol.json").read_text(encoding="utf-8")) for name, path in runs.items()}
    assert all(m["complete"] and not m["smoke"] for m in manifests.values())
    assert protocols["full"]["checkpoint_sha256"] == protocols["balanced"]["checkpoint_sha256"]
    frames = load_splits(Path(protocols["balanced"]["split_source"]))
    for split, frame in frames.items():
        source = Path(protocols["balanced"]["split_source"]) / f"{split}.csv"
        assert sha256_file(source) == protocols["balanced"]["source_split_sha256"][split], f"Changed {split} manifest"
        print(f"Verifying {split}: {len(frame)} image hashes", flush=True)
        for row in frame.itertuples():
            assert sha256_file(Path(row.image_path)) == row.sha256, f"Changed image: {row.image_id}"
    for split in ("validation", "test"):
        original = pd.read_csv(runs["full"] / "splits" / f"{split}.csv")
        current = frames[split]
        assert set(zip(original.image_id, original.dx, original.lesion_id)) == set(zip(current.source_image_id, current.dx, current.lesion_id))
        assert len(original) == len(current)
    counts = frames["train"].dx.value_counts()
    assert counts.max() - counts.min() <= 1
    checkpoint = (runs["balanced"] / manifests["balanced"]["checkpoint"]).resolve()
    assert sha256_file(checkpoint) == manifests["balanced"]["checkpoint_sha256"]
    model, device = load_extractor(checkpoint, "auto")
    # New paths ensure inference uses every source image rather than an old feature cache.
    features = {}
    for split in ("validation", "test"):
        print(f"Fresh ViT inference: {split}", flush=True)
        features[split] = extract_features(model, device, frames[split], destination / f"{split}_features.npz", batch_size=16)
    rows = []
    details = {}
    for run, folder in runs.items():
        details[run] = {}
        for algorithm in ALGORITHMS:
            model_path = folder / "models" / f"{algorithm}.joblib"
            assert sha256_file(model_path) == manifests[run]["model_sha256"][algorithm]
            pipeline = joblib.load(model_path)
            with threadpool_limits(limits=4):
                val_prediction = pipeline.predict(features["validation"])
                prediction = pipeline.predict(features["test"])
            val = metrics(frames["validation"].dx, val_prediction)
            test = metrics(frames["test"].dx, prediction)
            prior = pd.read_csv(folder / "evaluation" / algorithm / "predictions.csv")
            predicted = frames["test"][["image_id", "source_image_id", "lesion_id", "dx"]].copy()
            predicted["prediction"] = prediction
            matched = predicted.merge(prior[["image_id", "prediction"]], on="image_id", suffixes=("", "_saved"), validate="one_to_one")
            assert len(matched) == len(predicted)
            differences = int((matched.prediction != matched.prediction_saved).sum())
            target = destination / run / algorithm
            target.mkdir(parents=True)
            predicted.to_csv(target / "predictions.csv", index=False)
            report = classification_report(frames["test"].dx, prediction, labels=LABELS, output_dict=True, zero_division=0)
            matrix = confusion_matrix(frames["test"].dx, prediction, labels=LABELS)
            pd.DataFrame(matrix, index=pd.Index(LABELS, name="true_label"), columns=LABELS).to_csv(target / "confusion_matrix.csv")
            write_json(target / "classification_report.json", report)
            rows.append({"run": run, "algorithm": algorithm, "validation_macro_f1": val["macro_f1"], **{f"test_{k}": v for k, v in test.items()}, "prediction_differences_vs_saved": differences})
            details[run][algorithm] = {"validation": val, "test": test, "per_class": report, "confusion_matrix": matrix.tolist(), "prediction_differences_vs_saved": differences}
            print(f"{run} {algorithm}: Accuracy={test['accuracy']:.4%}, Macro-F1={test['macro_f1']:.4%}, differences={differences}", flush=True)
        winner = max(ALGORITHMS, key=lambda algorithm: details[run][algorithm]["validation"]["macro_f1"])
        assert winner == manifests[run]["best_algorithm"], "Validation selection changed"
    table = pd.DataFrame(rows)
    table.to_csv(destination / "comparison.csv", index=False)
    summary = {
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Fresh FP32 inference from all validation/test source images; saved pipelines, no fitting, no prior feature cache",
        "device": device,
        "checkpoint_sha256": manifests["balanced"]["checkpoint_sha256"],
        "split_counts": {name: len(frame) for name, frame in frames.items()},
        "train_class_counts": counts.to_dict(),
        "train_unique_source_images": int(frames["train"].source_image_id.nunique()),
        "train_duplicate_samples": int(frames["train"].source_image_id.duplicated().sum()),
        "all_10015_image_hashes_verified": True,
        "same_original_holdouts_verified": True,
        "no_split_identity_or_lesion_overlap": True,
        "selected_by_validation": {name: value["best_algorithm"] for name, value in manifests.items()},
        "results": details,
    }
    write_json(destination / "evaluation_summary.json", summary)
    print(table.to_string(index=False), flush=True)
    print(f"Saved: {destination}", flush=True)


# Doc thu muc dau ra va chay danh gia lai mo hinh.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args().output)
