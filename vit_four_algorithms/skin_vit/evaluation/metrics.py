"""Các chỉ số đánh giá phân loại đa lớp."""

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
)

from ..config import LABELS


# So sanh nhan that voi nhan du doan de tinh Accuracy, Precision, Recall va cac chi so F1.
def metrics(y_true, prediction):
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision_macro": float(precision_score(y_true, prediction, labels=LABELS, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, prediction, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, prediction, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, prediction, labels=LABELS, average="weighted", zero_division=0)),
    }
