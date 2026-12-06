"""Đánh giá test sau khi đã cố định lựa chọn bằng validation."""

import json
import time
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from ..config import LABELS
from ..evaluation.metrics import metrics
from ..files import write_json
from ..models.scores import model_scores


# Cham cac mo hinh da chot tren test, luu du doan tung anh va tra ve bang so sanh.
def evaluate_selected(args, output, frames, features, targets, selected, winner):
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
    return pd.DataFrame(comparison)
