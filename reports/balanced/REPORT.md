# So sánh DT, kNN, SVM, ANN trên đặc trưng ViT

Mô hình chọn theo validation Macro-F1: **SVM**.

Train cân bằng; 3798 ảnh nguồn, 4222 mẫu lặp. ViT đóng băng hoàn toàn.

Precision, Recall và F1 macro là trung bình đều giữa bảy lớp; weighted-F1 tính theo số ảnh mỗi lớp. Các chỉ số test dưới đây dùng cùng tập kiểm thử.

| Thuật toán | Validation Macro-F1 | Test Accuracy | Test Precision macro | Test Recall macro | Test Macro-F1 | Test Weighted-F1 | Test Balanced Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| DT | 60.78% | 74.34% | 65.33% | 60.22% | 61.44% | 75.73% | 60.22% |
| kNN | 66.09% | 77.37% | 69.29% | 71.31% | 68.99% | 79.19% | 71.31% |
| SVM | 68.25% | 78.59% | 71.26% | 66.11% | 66.92% | 79.91% | 66.11% |
| ANN | 66.91% | 80.10% | 70.37% | 71.30% | 70.01% | 81.34% | 71.30% |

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
| akiec | 66.67% | 57.14% | 61.54% | 28 |
| bcc | 58.33% | 56.00% | 57.14% | 50 |
| bkl | 52.86% | 67.27% | 59.20% | 110 |
| df | 87.50% | 50.00% | 63.64% | 14 |
| mel | 36.71% | 56.86% | 44.62% | 102 |
| nv | 90.97% | 81.32% | 85.87% | 669 |
| vasc | 64.29% | 52.94% | 58.06% | 17 |
| macro avg | 65.33% | 60.22% | 61.44% | 990 |
| weighted avg | 78.30% | 74.34% | 75.73% | 990 |

## Chi tiết từng lớp — kNN

| Lớp | Precision | Recall | F1 | Số ảnh |
|---|---:|---:|---:|---:|
| akiec | 61.29% | 67.86% | 64.41% | 28 |
| bcc | 62.71% | 74.00% | 67.89% | 50 |
| bkl | 62.32% | 78.18% | 69.35% | 110 |
| df | 90.00% | 64.29% | 75.00% | 14 |
| mel | 39.34% | 70.59% | 50.53% | 102 |
| nv | 96.03% | 79.52% | 87.00% | 669 |
| vasc | 73.33% | 64.71% | 68.75% | 17 |
| macro avg | 69.29% | 71.31% | 68.99% | 990 |
| weighted avg | 83.30% | 77.37% | 79.19% | 990 |

## Chi tiết từng lớp — SVM

| Lớp | Precision | Recall | F1 | Số ảnh |
|---|---:|---:|---:|---:|
| akiec | 65.38% | 60.71% | 62.96% | 28 |
| bcc | 69.39% | 68.00% | 68.69% | 50 |
| bkl | 60.28% | 77.27% | 67.73% | 110 |
| df | 100.00% | 57.14% | 72.73% | 14 |
| mel | 42.51% | 69.61% | 52.79% | 102 |
| nv | 94.55% | 82.96% | 88.38% | 669 |
| vasc | 66.67% | 47.06% | 55.17% | 17 |
| macro avg | 71.26% | 66.11% | 66.92% | 990 |
| weighted avg | 82.88% | 78.59% | 79.91% | 990 |

## Chi tiết từng lớp — ANN

| Lớp | Precision | Recall | F1 | Số ảnh |
|---|---:|---:|---:|---:|
| akiec | 62.07% | 64.29% | 63.16% | 28 |
| bcc | 71.43% | 70.00% | 70.71% | 50 |
| bkl | 63.38% | 81.82% | 71.43% | 110 |
| df | 81.82% | 64.29% | 72.00% | 14 |
| mel | 45.00% | 70.59% | 54.96% | 102 |
| nv | 95.55% | 83.41% | 89.07% | 669 |
| vasc | 73.33% | 64.71% | 68.75% | 17 |
| macro avg | 70.37% | 71.30% | 70.01% | 990 |
| weighted avg | 84.03% | 80.10% | 81.34% | 990 |

Đây là dữ liệu kiểm thử nội bộ đã có từ thí nghiệm trước; chưa phải xác nhận lâm sàng trên dữ liệu độc lập.
