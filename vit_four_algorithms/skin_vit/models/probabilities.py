"""Xác suất từng lớp dùng cho giao diện dự đoán."""

import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from ..config import LABELS


# Hoc cach doi diem SVM thanh xac suat tu dac trung va nhan validation.
def fit_svm_calibration(pipeline, features, labels, model_hash):
    scores = pipeline.decision_function(features)
    estimator = LogisticRegression(max_iter=1000).fit(scores, labels)
    if set(estimator.classes_) != set(LABELS):
        raise ValueError("Validation must contain all seven classes for calibration")
    return {
        "svm_sha256": model_hash,
        "input_classes": pipeline.classes_.tolist(),
        "output_classes": estimator.classes_.tolist(),
        "coef": estimator.coef_.tolist(),
        "intercept": estimator.intercept_.tolist(),
    }


# Doc he so hieu chinh dung voi phien ban SVM cua luot huan luyen.
def load_svm_calibration(manifest):
    calibration = manifest.get("svm_calibration")
    model_hash = manifest["model_sha256"]["SVM"]
    if calibration is None:
        # Hai goi mo hinh da phat hanh chua luu he so trong manifest.
        legacy = Path(__file__).with_name("released_svm_calibration.json")
        calibration = json.loads(legacy.read_text(encoding="utf-8")).get(model_hash)
    if calibration is not None and calibration["svm_sha256"] != model_hash:
        raise ValueError("Hệ số hiệu chỉnh không khớp với mô hình SVM.")
    return calibration


# Tinh xac suat tung lop va sap cot theo thu tu nhan cua du an.
def class_probabilities(pipeline, features, calibration=None):
    classes = list(pipeline.classes_)
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(features)
    else:
        if calibration is None:
            raise ValueError("SVM của lượt cũ chưa có hệ số xác suất. Hãy chạy lại lệnh train vào thư mục kết quả mới.")
        if classes != calibration["input_classes"]:
            raise ValueError("Thứ tự lớp của SVM không khớp với bộ hiệu chỉnh.")
        scores = pipeline.decision_function(features)
        logits = scores @ np.asarray(calibration["coef"]).T + calibration["intercept"]
        probabilities = softmax(logits, axis=1)
        classes = calibration["output_classes"]
    return probabilities[:, [classes.index(label) for label in LABELS]]
