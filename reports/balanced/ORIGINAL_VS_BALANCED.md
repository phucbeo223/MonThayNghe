# So sánh train gốc và train cân bằng

Cùng checkpoint ViT đóng băng, cùng cấu hình tìm kiếm, cùng validation/test. Mỗi lượt chọn cấu hình và thuật toán bằng Macro-F1 validation.

Mô hình chọn ở lượt gốc: **ANN**; ở lượt cân bằng: **SVM**.

Bộ cân bằng giảm mẫu lớp nhiều và lặp ảnh lớp ít, không tạo thêm ảnh độc lập. Chỉ train thay đổi; validation/test giữ nguyên.

| Thuật toán | Accuracy gốc | Accuracy cân bằng | Precision cân bằng | Recall gốc | Recall cân bằng | Macro-F1 gốc | Macro-F1 cân bằng | Chênh F1 (điểm %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DT | 80.00% | 74.34% | 65.33% | 55.88% | 60.22% | 61.17% | 61.44% | +0.27 |
| kNN | 83.33% | 77.37% | 69.29% | 63.47% | 71.31% | 68.38% | 68.99% | +0.60 |
| SVM | 83.13% | 78.59% | 71.26% | 62.54% | 66.11% | 68.98% | 66.92% | -2.06 |
| ANN | 82.73% | 80.10% | 70.37% | 67.52% | 71.30% | 69.67% | 70.01% | +0.34 |

Precision, Recall và F1 trong bảng dùng trung bình macro.

![So sánh hai lượt](original_vs_balanced.png)

[Kết quả đầy đủ lượt cân bằng](REPORT.md) · [CSV so sánh tất cả chỉ số](original_vs_balanced.csv)

Đây là so sánh nội bộ trên bộ kiểm thử đã có từ trước, không phải kiểm định lâm sàng bên ngoài.
