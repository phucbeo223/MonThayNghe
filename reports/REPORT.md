# So sánh DT, kNN, SVM, ANN trên đặc trưng ViT

Mô hình chọn theo validation Macro-F1: **ANN**.

Precision, Recall và F1 macro là trung bình đều giữa bảy lớp; weighted-F1 tính theo số ảnh mỗi lớp. Các chỉ số test dưới đây dùng cùng tập kiểm thử.

| Thuật toán | Validation Macro-F1 | Test Accuracy | Test Precision macro | Test Recall macro | Test Macro-F1 | Test Weighted-F1 | Test Balanced Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| DT | 61.01% | 80.00% | 75.94% | 55.88% | 61.17% | 79.44% | 55.88% |
| kNN | 67.35% | 83.33% | 76.74% | 63.47% | 68.38% | 82.77% | 63.47% |
| SVM | 67.13% | 83.13% | 80.95% | 62.54% | 68.98% | 82.62% | 62.54% |
| ANN | 69.66% | 82.73% | 73.35% | 67.52% | 69.67% | 82.70% | 67.52% |

Balanced Accuracy bằng Recall macro trong bài toán phân loại đa lớp này.

Điểm số test không dùng để chọn thuật toán. Thời gian dự đoán trong CSV chỉ tính bộ phân loại, chưa gồm ViT.

## Ma trận nhầm lẫn

Hàng là nhãn thật, cột là nhãn dự đoán. Bản chuẩn hóa theo hàng có đường chéo là Recall từng lớp.

![Confusion matrices — số lượng](confusion_matrices.png)

![Confusion matrices — chuẩn hóa theo hàng](confusion_matrices_normalized.png)

| Thuật toán | Số lượng | Chuẩn hóa theo hàng | CSV |
|---|---|---|---|
| DT | [PNG](evaluation/DT/confusion_matrix.png) | [PNG](evaluation/DT/confusion_matrix_normalized.png) | [CSV](evaluation/DT/confusion_matrix.csv) |
| kNN | [PNG](evaluation/kNN/confusion_matrix.png) | [PNG](evaluation/kNN/confusion_matrix_normalized.png) | [CSV](evaluation/kNN/confusion_matrix.csv) |
| SVM | [PNG](evaluation/SVM/confusion_matrix.png) | [PNG](evaluation/SVM/confusion_matrix_normalized.png) | [CSV](evaluation/SVM/confusion_matrix.csv) |
| ANN | [PNG](evaluation/ANN/confusion_matrix.png) | [PNG](evaluation/ANN/confusion_matrix_normalized.png) | [CSV](evaluation/ANN/confusion_matrix.csv) |

## Chi tiết từng lớp — DT

| Lớp | Precision | Recall | F1 | Số ảnh |
|---|---:|---:|---:|---:|
| akiec | 69.23% | 64.29% | 66.67% | 28 |
| bcc | 76.47% | 52.00% | 61.90% | 50 |
| bkl | 61.72% | 71.82% | 66.39% | 110 |
| df | 100.00% | 28.57% | 44.44% | 14 |
| mel | 50.52% | 48.04% | 49.25% | 102 |
| nv | 87.90% | 91.18% | 89.51% | 669 |
| vasc | 85.71% | 35.29% | 50.00% | 17 |
| macro avg | 75.94% | 55.88% | 61.17% | 990 |
| weighted avg | 80.17% | 80.00% | 79.44% | 990 |

## Chi tiết từng lớp — kNN

| Lớp | Precision | Recall | F1 | Số ảnh |
|---|---:|---:|---:|---:|
| akiec | 69.23% | 64.29% | 66.67% | 28 |
| bcc | 70.83% | 68.00% | 69.39% | 50 |
| bkl | 73.58% | 70.91% | 72.22% | 110 |
| df | 87.50% | 50.00% | 63.64% | 14 |
| mel | 57.95% | 50.00% | 53.68% | 102 |
| nv | 89.22% | 94.02% | 91.56% | 669 |
| vasc | 88.89% | 47.06% | 61.54% | 17 |
| macro avg | 76.74% | 63.47% | 68.38% | 990 |
| weighted avg | 82.74% | 83.33% | 82.77% | 990 |

## Chi tiết từng lớp — SVM

| Lớp | Precision | Recall | F1 | Số ảnh |
|---|---:|---:|---:|---:|
| akiec | 68.00% | 60.71% | 64.15% | 28 |
| bcc | 82.05% | 64.00% | 71.91% | 50 |
| bkl | 72.64% | 70.00% | 71.30% | 110 |
| df | 100.00% | 50.00% | 66.67% | 14 |
| mel | 55.21% | 51.96% | 53.54% | 102 |
| nv | 88.72% | 94.02% | 91.29% | 669 |
| vasc | 100.00% | 47.06% | 64.00% | 17 |
| macro avg | 80.95% | 62.54% | 68.98% | 990 |
| weighted avg | 82.91% | 83.13% | 82.62% | 990 |

## Chi tiết từng lớp — ANN

| Lớp | Precision | Recall | F1 | Số ảnh |
|---|---:|---:|---:|---:|
| akiec | 55.88% | 67.86% | 61.29% | 28 |
| bcc | 73.91% | 68.00% | 70.83% | 50 |
| bkl | 68.10% | 71.82% | 69.91% | 110 |
| df | 88.89% | 57.14% | 69.57% | 14 |
| mel | 59.00% | 57.84% | 58.42% | 102 |
| nv | 90.77% | 91.18% | 90.98% | 669 |
| vasc | 76.92% | 58.82% | 66.67% | 17 |
| macro avg | 73.35% | 67.52% | 69.67% | 990 |
| weighted avg | 82.88% | 82.73% | 82.70% | 990 |

Đây là dữ liệu kiểm thử nội bộ đã có từ thí nghiệm trước; chưa phải xác nhận lâm sàng trên dữ liệu độc lập.
