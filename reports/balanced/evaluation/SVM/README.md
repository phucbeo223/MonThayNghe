# ViT + SVM — Confusion matrix

990 ảnh test. **Hàng là nhãn thật, cột là nhãn dự đoán.** `n` là số ảnh thật của từng lớp.

## Số lượng ảnh

![Ma trận số lượng](confusion_matrix.png)

## Chuẩn hóa theo hàng

![Ma trận tỷ lệ](confusion_matrix_normalized.png)

Mỗi hàng có tổng 100% (có thể chênh lệch nhỏ do làm tròn). Đường chéo biểu diễn Recall của từng lớp.

[CSV số lượng](confusion_matrix.csv) · [CSV chuẩn hóa, giá trị 0–1](confusion_matrix_normalized.csv) · [Precision/Recall/F1](classification_report.csv) · [Báo cáo tổng hợp](../../REPORT.md)
