"""Phân biệt xác suất đầu ra và decision score của SVM."""

from ..config import LABELS


# Lay xac suat hoac diem quyet dinh SVM, roi sap cac cot diem theo thu tu bay nhan.
def model_scores(pipeline, features):
    """Return scores with an explicit meaning; SVM margins are NOT probabilities."""
    classes = list(pipeline.classes_)
    if hasattr(pipeline, "predict_proba"):
        scores = pipeline.predict_proba(features)
        meaning = "Xác suất đầu ra của mô hình (chưa hiệu chỉnh)"
    else:
        scores = pipeline.decision_function(features)
        meaning = "Điểm quyết định SVM (không phải xác suất)"
    order = [classes.index(label) for label in LABELS]
    return scores[:, order], meaning
