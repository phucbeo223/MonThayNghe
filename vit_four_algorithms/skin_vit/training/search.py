"""Huấn luyện và chọn cấu hình, thuật toán bằng Macro-F1 validation."""

import json
import time
import warnings
import joblib
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from ..config import ALGORITHMS
from ..evaluation.metrics import metrics
from ..files import write_json
from ..models.classifiers import candidates


def search_classifiers(args, output, features, targets):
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
    return selected, search_rows, winner
