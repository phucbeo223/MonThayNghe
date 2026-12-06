"""Export saved confusion matrices as count and row-normalized PNG figures."""

import argparse
from pathlib import Path

from ..config import PROJECT

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Doc ma tran tu CSV va kiem tra nhan hang, nhan cot va cac gia tri dem.
def load_matrix(path):
    frame = pd.read_csv(path, index_col=0)
    if frame.index.tolist() != frame.columns.tolist():
        raise ValueError(f"Row/column labels differ: {path}")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, values.astype(int)).all():
        raise ValueError(f"Expected finite nonnegative counts: {path}")
    return frame.columns.tolist(), values.astype(int)


# Ve ma tran nham lan theo so anh hoac ti le tren tung hang nhan that.
def draw_matrix(axis, counts, labels, title, normalized=False, vmax=None):
    support = counts.sum(axis=1)
    fractions = np.divide(counts, support[:, None], out=np.zeros_like(counts, dtype=float), where=support[:, None] != 0)
    displayed = fractions * 100 if normalized else counts
    maximum = 100 if normalized else max(1, int(counts.max()) if vmax is None else vmax)
    graphic = axis.imshow(displayed, cmap="Blues", vmin=0, vmax=maximum)
    axis.set(
        xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
        xticklabels=labels, yticklabels=[f"{label} (n={size})" for label, size in zip(labels, support)],
        xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế", title=title,
    )
    axis.tick_params(axis="both", labelsize=10)
    axis.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    axis.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.6)
    axis.tick_params(which="minor", bottom=False, left=False)
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = displayed[row, column]
            text = f"{value:.1f}%" if normalized else str(int(value))
            axis.text(column, row, text, ha="center", va="center", fontsize=10,
                      color="white" if value > maximum / 2 else "#152e48")
    return graphic, fractions


# Xuat ma tran nham lan cua tung thuat toan va anh tong hop cho bon mo hinh.
def export_confusion_matrices(output, algorithms=("DT", "kNN", "SVM", "ANN")):
    output = Path(output)
    matrices = []
    common_labels = None
    common_support = None
    for algorithm in algorithms:
        destination = output / "evaluation" / algorithm
        labels, counts = load_matrix(destination / "confusion_matrix.csv")
        if common_labels is not None and (labels != common_labels or not np.array_equal(counts.sum(axis=1), common_support)):
            raise ValueError("All algorithms must evaluate the same labels and class supports")
        common_labels, common_support = labels, counts.sum(axis=1)
        matrices.append((algorithm, labels, counts))
        for normalized, filename in ((False, "confusion_matrix.png"), (True, "confusion_matrix_normalized.png")):
            figure, axis = plt.subplots(figsize=(9.8, 8.4), layout="constrained")
            suffix = "tỷ lệ theo hàng" if normalized else "số ảnh"
            graphic, fractions = draw_matrix(axis, counts, labels, f"ViT + {algorithm} — Ma trận nhầm lẫn ({suffix})\n{counts.sum()} ảnh test", normalized)
            figure.colorbar(graphic, ax=axis, label="Tỷ lệ theo hàng (%)" if normalized else "Số ảnh", shrink=0.86)
            figure.savefig(destination / filename, dpi=180)
            plt.close(figure)
        pd.DataFrame(fractions, index=pd.Index(labels, name="true_label"), columns=labels).to_csv(destination / "confusion_matrix_normalized.csv")
        (destination / "README.md").write_text(
            f"# ViT + {algorithm} — Confusion matrix\n\n"
            f"{counts.sum()} ảnh test. **Hàng là nhãn thật, cột là nhãn dự đoán.** `n` là số ảnh thật của từng lớp.\n\n"
            "## Số lượng ảnh\n\n![Ma trận số lượng](confusion_matrix.png)\n\n"
            "## Chuẩn hóa theo hàng\n\n![Ma trận tỷ lệ](confusion_matrix_normalized.png)\n\n"
            "Mỗi hàng có tổng 100% (có thể chênh lệch nhỏ do làm tròn). Đường chéo biểu diễn Recall của từng lớp.\n\n"
            "[CSV số lượng](confusion_matrix.csv) · [CSV chuẩn hóa, giá trị 0–1](confusion_matrix_normalized.csv) · "
            "[Precision/Recall/F1](classification_report.csv) · [Báo cáo tổng hợp](../../REPORT.md)\n",
            encoding="utf-8",
        )
    if len(matrices) == 4:
        maximum = max(int(counts.max()) for _, _, counts in matrices)
        for normalized, filename in ((False, "confusion_matrices.png"), (True, "confusion_matrices_normalized.png")):
            figure, axes = plt.subplots(2, 2, figsize=(16, 14), layout="constrained")
            for axis, (algorithm, labels, counts) in zip(axes.flat, matrices):
                graphic, _ = draw_matrix(axis, counts, labels, f"ViT + {algorithm}", normalized, maximum)
            figure.colorbar(graphic, ax=axes.ravel().tolist(), label="Tỷ lệ theo hàng (%)" if normalized else "Số ảnh", shrink=0.8, fraction=0.025)
            suffix = "Chuẩn hóa theo hàng (%)" if normalized else "Số lượng ảnh"
            figure.suptitle(f"Ma trận nhầm lẫn — {suffix} — {int(common_support.sum())} ảnh test", fontsize=18)
            figure.savefig(output / filename, dpi=180)
            plt.close(figure)


# Doc thu muc ket qua va chay xuat hinh ma tran nham lan.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/full")
    args = parser.parse_args()
    export_confusion_matrices(args.output)
    print(f"Exported count and normalized confusion matrices to {args.output.resolve()}")
