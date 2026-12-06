"""Compare original and balanced training while preserving the same holdouts."""

import argparse
import json
from pathlib import Path

from ..config import PROJECT

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Kiem tra hai luot dung cung tap danh gia, tinh chenh lech giua train goc va train can bang.
def compare(original, balanced):
    original, balanced = Path(original), Path(balanced)
    protocols = [json.loads((folder / "protocol.json").read_text(encoding="utf-8")) for folder in (original, balanced)]
    manifests = [json.loads((folder / "manifest.json").read_text(encoding="utf-8")) for folder in (original, balanced)]
    if any(not item.get("complete") or item.get("smoke") for item in manifests):
        raise ValueError("Both runs must be completed full experiments")
    for field in ("checkpoint_sha256", "feature_version", "seed"):
        if protocols[0][field] != protocols[1][field]:
            raise ValueError(f"Experiments use different {field}")
    # Compare identities, not CSV paths: balanced data copies use different filenames.
    for split in ("validation", "test"):
        frames = [pd.read_csv(folder / "splits" / f"{split}.csv") for folder in (original, balanced)]
        memberships = []
        for frame in frames:
            ids = frame.get("source_image_id", frame.image_id)
            memberships.append(set(zip(ids, frame.dx, frame.lesion_id)))
        if memberships[0] != memberships[1] or len(frames[0]) != len(frames[1]):
            raise ValueError(f"Held-out {split} membership differs")
    tables = [pd.read_csv(folder / "comparison.csv").set_index("algorithm") for folder in (original, balanced)]
    rows = []
    for algorithm in ("DT", "kNN", "SVM", "ANN"):
        row = {"algorithm": algorithm}
        for metric in ("validation_macro_f1", "test_accuracy", "test_precision_macro", "test_recall_macro", "test_macro_f1", "test_weighted_f1", "test_balanced_accuracy"):
            before, after = float(tables[0].loc[algorithm, metric]), float(tables[1].loc[algorithm, metric])
            row[f"original_{metric}"] = before
            row[f"balanced_{metric}"] = after
            row[f"delta_{metric}_percentage_points"] = (after - before) * 100
        rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(balanced / "original_vs_balanced.csv", index=False)
    positions = np.arange(len(data))
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for axis, metric, title in zip(axes, ("test_macro_f1", "test_recall_macro"), ("Test Macro-F1", "Test Recall macro")):
        axis.bar(positions - 0.18, data[f"original_{metric}"] * 100, width=0.36, label="Train gốc", color="#0284c7")
        axis.bar(positions + 0.18, data[f"balanced_{metric}"] * 100, width=0.36, label="Train cân bằng", color="#0d9488")
        axis.set(xticks=positions, xticklabels=data.algorithm, ylim=(0, 100), ylabel="%", title=title)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend()
    figure.suptitle(f"Cùng checkpoint ViT và cùng {protocols[0]['split_counts']['test']} ảnh test; chỉ thay tập train")
    figure.savefig(balanced / "original_vs_balanced.png", dpi=180)
    plt.close(figure)
    lines = [
        "# So sánh train gốc và train cân bằng", "",
        "Cùng checkpoint ViT đóng băng, cùng cấu hình tìm kiếm, cùng validation/test. Mỗi lượt chọn cấu hình và thuật toán bằng Macro-F1 validation.", "",
        f"Mô hình chọn ở lượt gốc: **{manifests[0]['best_algorithm']}**; ở lượt cân bằng: **{manifests[1]['best_algorithm']}**.", "",
        "Bộ cân bằng giảm mẫu lớp nhiều và lặp ảnh lớp ít, không tạo thêm ảnh độc lập. Chỉ train thay đổi; validation/test giữ nguyên.", "",
        "| Thuật toán | Accuracy gốc | Accuracy cân bằng | Precision cân bằng | Recall gốc | Recall cân bằng | Macro-F1 gốc | Macro-F1 cân bằng | Chênh F1 (điểm %) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = [row[key] for key in (
            "original_test_accuracy", "balanced_test_accuracy", "balanced_test_precision_macro",
            "original_test_recall_macro", "balanced_test_recall_macro", "original_test_macro_f1", "balanced_test_macro_f1",
        )]
        lines.append("| " + row["algorithm"] + " | " + " | ".join(f"{value:.2%}" for value in values) + f" | {row['delta_test_macro_f1_percentage_points']:+.2f} |")
    lines += ["", "Precision, Recall và F1 trong bảng dùng trung bình macro.", "", "![So sánh hai lượt](original_vs_balanced.png)", "", "[Kết quả đầy đủ lượt cân bằng](REPORT.md) · [CSV so sánh tất cả chỉ số](original_vs_balanced.csv)", "", "Đây là so sánh nội bộ trên bộ kiểm thử đã có từ trước, không phải kiểm định lâm sàng bên ngoài."]
    (balanced / "ORIGINAL_VS_BALANCED.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(data[["algorithm", "original_test_macro_f1", "balanced_test_macro_f1", "delta_test_macro_f1_percentage_points"]].to_string(index=False))


# Doc duong dan hai luot thi nghiem va chay so sanh ket qua.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = PROJECT / "artifacts"
    parser.add_argument("--original", type=Path, default=base / "full")
    parser.add_argument("--balanced", type=Path, default=base / "balanced")
    args = parser.parse_args()
    compare(args.original, args.balanced)
