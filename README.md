# MonThayNghe — ViT và bốn thuật toán phân loại tổn thương da

Đồ án xây dựng hệ thống có giao diện, so sánh các thuật toán đã học để chọn mô hình tích hợp vào ứng dụng.

**Quy trình:** ảnh RGB → ViT-B/16 cố định → vector 768 đặc trưng → **DT / kNN / SVM / ANN–MLP** → so sánh → chọn mô hình → dự đoán trên giao diện Gradio tiếng Việt.

ViT được dùng chung để trích xuất đặc trưng; bốn bộ phân loại được huấn luyện độc lập. Bộ chuẩn hóa chỉ fit trên train. Mỗi thuật toán thử ba cấu hình; chọn cấu hình và thuật toán bằng Macro-F1 validation, sau đó mới báo cáo test.

## Kết quả đã chạy

Bộ chia HAM10000 theo `lesion_id`: **8.020 train / 1.005 validation / 990 test**.

| Thuật toán | Validation Macro-F1 | Test Accuracy | Test Precision macro | Test Recall macro | Test Macro-F1 |
|---|---:|---:|---:|---:|---:|
| DT | 61,01% | 80,00% | 75,94% | 55,88% | 61,17% |
| kNN | 67,35% | 83,33% | 76,74% | 63,47% | 68,38% |
| SVM | 67,13% | 83,13% | 80,95% | 62,54% | 68,98% |
| **ANN–MLP** | **69,66%** | **82,73%** | **73,35%** | **67,52%** | **69,67%** |

**ANN–MLP được chọn theo validation Macro-F1.** Macro là trung bình đều giữa bảy lớp. Báo cáo có thêm Weighted-F1, Balanced Accuracy và Precision/Recall/F1 theo từng lớp: [báo cáo đầy đủ](reports/REPORT.md), [CSV kết quả](reports/comparison.csv), [cấu hình thí nghiệm](reports/protocol.json).

![So sánh Macro-F1](reports/comparison.png)

## Ma trận nhầm lẫn

**Hàng là nhãn thật, cột là nhãn dự đoán.** Bản số lượng biểu diễn số ảnh; bản chuẩn hóa theo hàng biểu diễn tỷ lệ %, với đường chéo là Recall từng lớp. Tất cả dùng cùng 990 ảnh test.

![Ma trận nhầm lẫn của bốn thuật toán](reports/confusion_matrices.png)

[Xem bảng tổng hợp chuẩn hóa theo hàng](reports/confusion_matrices_normalized.png).

| Thuật toán | Ảnh số lượng | Ảnh chuẩn hóa | Dữ liệu CSV |
|---|---|---|---|
| DT | [PNG](reports/evaluation/DT/confusion_matrix.png) | [PNG](reports/evaluation/DT/confusion_matrix_normalized.png) | [CSV](reports/evaluation/DT/confusion_matrix.csv) |
| kNN | [PNG](reports/evaluation/kNN/confusion_matrix.png) | [PNG](reports/evaluation/kNN/confusion_matrix_normalized.png) | [CSV](reports/evaluation/kNN/confusion_matrix.csv) |
| SVM | [PNG](reports/evaluation/SVM/confusion_matrix.png) | [PNG](reports/evaluation/SVM/confusion_matrix_normalized.png) | [CSV](reports/evaluation/SVM/confusion_matrix.csv) |
| ANN | [PNG](reports/evaluation/ANN/confusion_matrix.png) | [PNG](reports/evaluation/ANN/confusion_matrix_normalized.png) | [CSV](reports/evaluation/ANN/confusion_matrix.csv) |

Xuất lại ảnh từ CSV đã lưu, không cần huấn luyện lại:

```powershell
.\.venv\Scripts\python.exe .\vit_four_algorithms\export_confusion_matrices.py --output .\reports
```

## Chạy giao diện trên Windows

Cần Python 3.10 trở lên. Từ thư mục gốc repository:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\vit_four_algorithms\requirements.txt
.\vit_four_algorithms\download_models.ps1
.\vit_four_algorithms\web.ps1
```

Mở **http://127.0.0.1:7862**. Giao diện có tải ảnh, chọn tự động hoặc từng thuật toán, xem điểm từng lớp, bảng so sánh, ma trận nhầm lẫn và Precision/Recall/F1 từng lớp. Mặc định tự chọn CUDA nếu có, nếu không dùng CPU; có thể chạy `web.ps1 -Device cpu`.

Mã nguồn và kết quả gọn nằm trong Git. Checkpoint ViT cùng bốn bộ phân loại nằm trong [Release v1.0.0](https://github.com/phucbeo223/MonThayNghe/releases/tag/v1.0.0), do checkpoint vượt giới hạn kích thước file GitHub. Script tải mô hình kiểm tra SHA-256 trước khi giải nén. Không cần bộ ảnh HAM10000 để chạy dự đoán với mô hình đã có.

## Huấn luyện lại

Chuẩn bị thư mục chứa ba CSV `train.csv`, `validation.csv`, `test.csv`, mỗi CSV có `image_id`, `lesion_id`, `dx`, `image_path`. Đường dẫn ảnh phải tồn tại trên máy đang chạy. Các tập phải tách biệt theo tổn thương, bao gồm đủ bảy nhãn `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`.

```powershell
.\.venv\Scripts\python.exe .\vit_four_algorithms\train.py --splits "D:\HAM10000\splits"
```

Tải gói mô hình trước để dùng snapshot ViT mặc định, hoặc chỉ định `--checkpoint`. Dùng `--output` cho lần chạy mới; `--overwrite` chỉ khi chủ động ghi đè kết quả cũ. Dữ liệu ảnh, cache đặc trưng và môi trường Python không được đưa lên repository.

Hướng dẫn chi tiết: [vit_four_algorithms/README.md](vit_four_algorithms/README.md).

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\vit_four_algorithms\tests -v
```

Đã kiểm tra tách tổn thương, thứ tự cache, chuẩn hóa chỉ học từ train, lưu/nạp bốn bộ phân loại và ngăn sử dụng kết quả smoke để triển khai. Bốn mô hình đã được kiểm tra suy luận trên ảnh thật; Precision/Recall/F1 được đối chiếu với các dự đoán đã lưu.

ViT kế thừa checkpoint từ thí nghiệm trước trên HAM10000; test là bộ kiểm thử nội bộ đã sử dụng trước đó, chưa phải đánh giá trên dữ liệu lâm sàng độc lập. Ứng dụng phục vụ học tập và nghiên cứu, không thay thế chẩn đoán của bác sĩ.
