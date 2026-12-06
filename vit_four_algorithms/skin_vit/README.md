# Bản đồ code để đọc và bảo vệ

Tại thư mục dự án, chạy `python -m skin_vit --help` để xem các lệnh. Trên Windows, mở giao diện bằng `.\scripts\web.ps1`.

## Nên đọc trước

| Thứ tự | File | Nội dung và câu hỏi nên chuẩn bị |
|---|---|---|
| 1 | [data/images.py](data/images.py) | Ảnh được chuyển RGB, resize 224×224 và chuẩn hóa thế nào? |
| 2 | [models/vit.py](models/vit.py) | Vì sao bỏ đầu phân loại? Đóng băng trọng số khác `eval()` thế nào? |
| 3 | [data/features.py](data/features.py) | Lấy vector CLS 768 chiều và tái sử dụng cache ra sao? |
| 4 | [models/decision_tree.py](models/decision_tree.py) | DT: ý nghĩa `max_depth`, `min_samples_leaf`. |
| 5 | [models/knn.py](models/knn.py) | kNN: số hàng xóm và trọng số theo khoảng cách. |
| 6 | [models/svm.py](models/svm.py) | SVM: kernel RBF, `C`, `gamma`. |
| 7 | [models/ann.py](models/ann.py) | ANN–MLP: số tầng, số neuron, regularization, số vòng lặp. |
| 8 | [models/classifiers.py](models/classifiers.py) | Vì sao ghép `StandardScaler` với bộ phân loại bằng Pipeline? |
| 9 | [training/search.py](training/search.py) | Fit train, chọn cấu hình và thuật toán bằng Macro-F1 validation. |
| 10 | [training/evaluate.py](training/evaluate.py) | Đánh giá test sau khi đã chọn; lưu confusion matrix và dự đoán. |
| 11 | [evaluation/metrics.py](evaluation/metrics.py) | Accuracy, Macro-F1, Weighted-F1, Balanced Accuracy. |
| 12 | [models/predictor.py](models/predictor.py) | Luồng dự đoán một ảnh mới và nạp mô hình đã lưu. |

## Luồng huấn luyện bốn thuật toán

```text
python -m skin_vit train
  → training/cli.py          Đọc tham số dòng lệnh
  → training/pipeline.py     Điều phối các bước
      → prepare.py          Bộ chia, snapshot, protocol
      → features.py         Cùng ViT đóng băng cho ba bộ chia
      → search.py           Huấn luyện và chọn bằng validation
      → evaluate.py         Đánh giá test sau khi cố định lựa chọn
      → evaluation/         Xuất bảng, biểu đồ, báo cáo
```

`data/splits.py` kiểm tra các bộ chia không trùng ảnh, tổn thương và ảnh nguồn.
`config.py` luôn xác định đường dẫn từ thư mục gốc dự án, không từ nơi chạy lệnh.

## Luồng giao diện

```text
python -m skin_vit web → ui/cli.py → ui/app.py → ui/controller.py → models/predictor.py
```

- `ui/app.py`: bố cục ba tab và liên kết nút bấm.
- `ui/controller.py`: trạng thái sẵn sàng, nạp Predictor lần đầu, xử lý dự đoán.
- `ui/tables.py`: bảng so sánh kết quả; `ui/style.py`: CSS.
- `models/scores.py`: phân biệt xác suất đầu ra chưa hiệu chỉnh và decision score của SVM.
- `models/probabilities.py`: tính xác suất hiển thị cho từng ảnh. SVM dùng hồi quy logistic học trên validation sau khi chọn mô hình. DT, kNN và ANN dùng xác suất trực tiếp của bộ phân loại.

## Full fine-tuning ViT là thí nghiệm riêng

`python -m skin_vit finetune` gọi các bước trong `experiments/`:

| File | Trách nhiệm |
|---|---|
| `cli.py` | Tham số epochs, learning rate, batch size, accumulation, patience. |
| `finetune.py` | Điều phối và lưu trạng thái tiến trình. |
| `setup.py` | Kiểm tra dữ liệu, nạp ViT và mở toàn bộ trọng số. |
| `loop.py` | AdamW, backward, gradient accumulation, clipping, early stopping. |
| `evaluation.py` | Dataset có nhãn, đánh giá và lưu checkpoint. |
| `results.py` | Nạp checkpoint tốt nhất, đánh giá test và xuất biểu đồ. |

Luồng này cập nhật trọng số ViT. Luồng bốn thuật toán trong `training/` dùng ViT đóng băng.

## Các tiện ích

| Lệnh ở thư mục gốc | Code thực hiện |
|---|---|
| `python -m skin_vit restore` | `data/restore.py` |
| `python -m skin_vit cache` | `data/balanced_cache.py` |
| `python -m skin_vit confusion` | `evaluation/confusion.py` |
| `python -m skin_vit compare` | `evaluation/compare.py` |
| `python -m skin_vit evaluate` | `evaluation/balanced.py` |

Mô hình và kết quả hiện có trong `assets/`, `artifacts/` được dùng lại.
