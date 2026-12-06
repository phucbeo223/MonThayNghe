"""Display/export existing evaluation results without retraining models."""

import json
from pathlib import Path

import pandas as pd

from .confusion import export_confusion_matrices


# Doc bao cao cua mot thuat toan va lap bang Precision, Recall, F1 va so anh theo lop.
def classification_table(output: Path, algorithm: str) -> pd.DataFrame:
    columns = ["Mã lớp", "Precision (%)", "Recall (%)", "F1 (%)", "Số ảnh"]
    path = Path(output) / "evaluation" / algorithm / "classification_report.json"
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for label, values in report.items():
        if not isinstance(values, dict):
            continue
        rows.append({
            "Mã lớp": label,
            "Precision (%)": round(values["precision"] * 100, 2),
            "Recall (%)": round(values["recall"] * 100, 2),
            "F1 (%)": round(values["f1-score"] * 100, 2),
            "Số ảnh": int(values["support"]),
        })
    return pd.DataFrame(rows, columns=columns)


# Tong hop ket qua, bang theo lop va ma tran nham lan thanh bao cao thi nghiem.
def write_report(frame: pd.DataFrame, output: Path, winner: str) -> None:
    output = Path(output)
    export_confusion_matrices(output, frame.algorithm.tolist())
    lines = [
        "# So sánh DT, kNN, SVM, ANN trên đặc trưng ViT", "",
        f"Mô hình chọn theo validation Macro-F1: **{winner}**.", "",
        "Precision, Recall và F1 macro là trung bình đều giữa bảy lớp; weighted-F1 tính theo số ảnh mỗi lớp. Các chỉ số test dưới đây dùng cùng tập kiểm thử.", "",
        "| Thuật toán | Validation Macro-F1 | Test Accuracy | Test Precision macro | Test Recall macro | Test Macro-F1 | Test Weighted-F1 | Test Balanced Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frame.to_dict(orient="records"):
        values = [row[column] for column in (
            "validation_macro_f1", "test_accuracy", "test_precision_macro",
            "test_recall_macro", "test_macro_f1", "test_weighted_f1", "test_balanced_accuracy",
        )]
        lines.append("| " + row["algorithm"] + " | " + " | ".join(f"{value:.2%}" for value in values) + " |")
    lines += [
        "", "Balanced Accuracy bằng Recall macro trong bài toán phân loại đa lớp này.", "",
        "Điểm số test không dùng để chọn thuật toán. Thời gian dự đoán trong CSV chỉ tính bộ phân loại, chưa gồm ViT.", "",
        "## Ma trận nhầm lẫn", "",
        "Hàng là nhãn thật, cột là nhãn dự đoán. Bản chuẩn hóa theo hàng có đường chéo là Recall từng lớp.", "",
        "![Confusion matrices — số lượng](confusion_matrices.png)", "",
        "![Confusion matrices — chuẩn hóa theo hàng](confusion_matrices_normalized.png)", "",
        "| Thuật toán | Số lượng | Chuẩn hóa theo hàng | CSV |", "|---|---|---|---|",
    ]
    protocol_path = output / "protocol.json"
    protocol = {}
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        distribution = protocol.get("training_distribution", {})
        if distribution:
            description = "cân bằng theo số mẫu" if distribution.get("balanced") else "chưa cân bằng"
            lines.insert(4, f"Train {description}; {distribution['train_unique_source_images']} ảnh nguồn, {distribution['train_duplicate_samples']} mẫu lặp. ViT đóng băng hoàn toàn.\n")
    for algorithm in frame.algorithm:
        prefix = f"evaluation/{algorithm}"
        lines.append(f"| {algorithm} | [PNG]({prefix}/confusion_matrix.png) | [PNG]({prefix}/confusion_matrix_normalized.png) | [CSV]({prefix}/confusion_matrix.csv) |")
    lines.append("")
    for algorithm in frame.algorithm:
        details = classification_table(output, algorithm)
        if details.empty:
            continue
        details.to_csv(output / "evaluation" / algorithm / "classification_report.csv", index=False)
        lines += [
            f"## Chi tiết từng lớp — {algorithm}", "",
            "| Lớp | Precision | Recall | F1 | Số ảnh |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, precision, recall, f1, support in details.itertuples(index=False, name=None):
            lines.append(f"| {label} | {precision:.2f}% | {recall:.2f}% | {f1:.2f}% | {support} |")
        lines.append("")
    source = protocol.get("dataset_source", {})
    if source:
        lines.append("Lượt này dùng ảnh và nhãn do người dùng tải lên" + (", bổ sung vào train và giữ lại validation/test của lượt trước." if source.get("mode") == "append" else ", chia train/validation/test theo nhóm xấp xỉ 60/20/20."))
        lines.append("ViT tiếp tục đóng băng; chưa xác lập tính độc lập với dữ liệu đã dùng để học checkpoint. Kết quả chưa phải xác nhận lâm sàng.")
        if not source.get("metadata_supplied"):
            lines.append("Không có metadata tổn thương/bệnh nhân: chỉ kiểm tra ảnh trùng bằng SHA-256, chưa xác nhận tách theo tổn thương hoặc bệnh nhân.")
    else:
        lines.append("Đây là dữ liệu kiểm thử nội bộ đã có từ thí nghiệm trước; chưa phải xác nhận lâm sàng trên dữ liệu độc lập.")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
