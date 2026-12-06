"""Định dạng bảng so sánh thuật toán trên giao diện."""

import pandas as pd


# Doc ket qua thi nghiem va dinh dang bang so sanh bon thuat toan cho giao dien.
def comparison_table(output):
    path = output / "comparison.csv"
    if not path.exists():
        return pd.DataFrame(columns=[
            "Thuật toán", "Được chọn", "Validation Macro-F1 (%)", "Test Accuracy (%)",
            "Test Precision macro (%)", "Test Recall macro (%)", "Test Macro-F1 (%)",
            "Test Weighted-F1 (%)", "Test Balanced Accuracy (%)", "Bộ phân loại (ms/ảnh)",
        ])
    raw = pd.read_csv(path)
    return pd.DataFrame({
        "Thuật toán": raw.algorithm,
        "Được chọn": raw.selected.map({True: "✓", False: ""}),
        "Validation Macro-F1 (%)": (raw.validation_macro_f1 * 100).round(2),
        "Test Accuracy (%)": (raw.test_accuracy * 100).round(2),
        "Test Precision macro (%)": (raw.test_precision_macro * 100).round(2),
        "Test Recall macro (%)": (raw.test_recall_macro * 100).round(2),
        "Test Macro-F1 (%)": (raw.test_macro_f1 * 100).round(2),
        "Test Weighted-F1 (%)": (raw.test_weighted_f1 * 100).round(2),
        "Test Balanced Accuracy (%)": (raw.test_balanced_accuracy * 100).round(2),
        "Bộ phân loại (ms/ảnh)": raw.classifier_ms_per_image.round(3),
    })
