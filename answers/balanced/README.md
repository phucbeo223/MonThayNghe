# Đáp án và dự đoán — bộ cân bằng

- [train_ground_truth.csv](train_ground_truth.csv): 8.020 nhãn train, gồm ID ảnh nguồn và cờ bản sao.
- [validation_ground_truth.csv](validation_ground_truth.csv): 1.005 nhãn validation.
- [test_ground_truth.csv](test_ground_truth.csv): 990 nhãn test.
- [test_predictions_all_models.csv](test_predictions_all_models.csv): cùng 990 ảnh test, nhãn thật, dự đoán DT/kNN/SVM/ANN và cột `*_correct` cho biết đúng/sai.
- [label_mapping.json](label_mapping.json): thứ tự mã lớp.

`true_label` là nhãn đáp án từ dữ liệu gốc; các cột `DT`, `kNN`, `SVM`, `ANN` là kết quả mô hình, không phải đáp án. `image_path` trong các bảng này được tính từ thư mục gốc repository sau khi tải dữ liệu vào `data/2`.

Các nhãn: `akiec` — dày sừng quang hóa/ung thư biểu mô trong biểu bì; `bcc` — ung thư biểu mô tế bào đáy; `bkl` — tổn thương dạng dày sừng lành tính; `df` — u xơ da; `mel` — u hắc tố ác tính; `nv` — nốt ruồi tế bào hắc tố; `vasc` — tổn thương mạch máu.

[Confusion matrix của bốn thuật toán](../../reports/balanced/confusion_matrices.png) · [Bản chuẩn hóa theo hàng](../../reports/balanced/confusion_matrices_normalized.png) · [Báo cáo](../../reports/balanced/REPORT.md).
