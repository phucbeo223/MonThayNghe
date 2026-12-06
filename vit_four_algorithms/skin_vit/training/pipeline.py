"""Điều phối các bước huấn luyện và lưu kết quả hoàn tất."""

import os
import traceback
from datetime import datetime, timezone
import pandas as pd

from ..config import ALGORITHMS, LABELS
from ..evaluation.plots import comparison_plot
from ..evaluation.reports import write_report
from ..files import sha256_file, write_json
from ..models.probabilities import fit_svm_calibration
from .prepare import prepare_training
from .features import build_features
from .search import search_classifiers
from .evaluate import evaluate_selected
from .progress import report_progress


# Quan ly thu muc ket qua va ghi trang thai thanh cong hoac loi cua luot huan luyen.
def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists() and not args.overwrite:
        raise FileExistsError(f"Completed run exists: {output}. Choose another --output or use --overwrite.")
    # Never expose an old completed manifest while overwriting classifier files.
    (output / "manifest.json").unlink(missing_ok=True)
    report_progress(output, 2, "Chuẩn bị checkpoint và kiểm tra bộ chia dữ liệu")
    try:
        execute(args, output)
    except Exception:
        write_json(output / "status.json", {"status": "failed", "error": traceback.format_exc()})
        raise


# Dieu phoi cac buoc chuan bi du lieu, trich dac trung, chon mo hinh va danh gia test.
def execute(args, output):
    frames, snapshot, checkpoint_hash, protocol = prepare_training(args, output)
    features, extraction_seconds = build_features(
        args, output, frames, snapshot, checkpoint_hash, protocol,
    )
    targets = {split: frame.dx.to_numpy() for split, frame in frames.items()}
    selected, search_rows, winner = search_classifiers(args, output, features, targets)
    model_hashes = {name: sha256_file(output / "models" / f"{name}.joblib") for name in ALGORITHMS}
    report_progress(output, 87, "Hiệu chỉnh xác suất SVM bằng tập validation")
    calibration = fit_svm_calibration(
        selected["SVM"]["pipeline"], features["validation"], targets["validation"], model_hashes["SVM"],
    )
    report_progress(output, 90, "Đánh giá bốn thuật toán trên tập test")
    frame = evaluate_selected(args, output, frames, features, targets, selected, winner)
    report_progress(output, 95, "Xuất báo cáo và ma trận nhầm lẫn")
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
        "model_sha256": model_hashes, "svm_calibration": calibration,
        "feature_extraction_seconds": extraction_seconds,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })
    write_json(output / "status.json", {"status": "complete", "progress": 100, "best_algorithm": winner, "smoke": args.smoke})
    print(frame[["algorithm", "validation_macro_f1", "test_accuracy", "test_macro_f1"]].to_string(index=False), flush=True)
    print(f"Selected: {winner}. Artifacts: {output}", flush=True)
