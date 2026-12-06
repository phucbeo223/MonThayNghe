# MonThayNghe — ViT và bốn thuật toán phân loại tổn thương da

Đồ án xây dựng hệ thống có giao diện, so sánh các thuật toán đã học để chọn mô hình tích hợp vào ứng dụng.

**Quy trình:** ảnh RGB → ViT-B/16 cố định → vector 768 đặc trưng → **DT / kNN / SVM / ANN–MLP** → so sánh → chọn mô hình → dự đoán trên giao diện Gradio tiếng Việt.

ViT được dùng chung để trích xuất đặc trưng; bốn bộ phân loại được huấn luyện độc lập. Bộ chuẩn hóa chỉ fit trên train. Mỗi thuật toán thử ba cấu hình; chọn cấu hình và thuật toán bằng Macro-F1 validation, sau đó mới báo cáo test.

## Bộ cân bằng, đáp án và confusion matrix

Đã chạy lại bốn thuật toán với **8.020 mẫu train cân bằng, 1.145–1.146 mẫu mỗi lớp**. ViT giữ nguyên và đóng băng hoàn toàn; validation/test vẫn là 1.005/990 ảnh.

| Thuật toán | Validation Macro-F1 | Test Accuracy | Test Precision macro | Test Recall macro | Test Macro-F1 |
|---|---:|---:|---:|---:|---:|
| DT | 60,78% | 74,34% | 65,33% | 60,22% | 61,44% |
| kNN | 66,09% | 77,37% | 69,29% | 71,31% | 68,99% |
| **SVM** | **68,25%** | **78,59%** | **71,26%** | **66,11%** | **66,92%** |
| ANN | 66,91% | 80,10% | 70,37% | 71,30% | 70,01% |

Trong lượt cân bằng, **SVM được chọn bằng Macro-F1 validation**. ANN có điểm test cao nhất nhưng test không dùng để lựa chọn.

- [Tải bộ ảnh cân bằng và mô hình đã huấn luyện — Release v1.1.0](https://github.com/phucbeo223/MonThayNghe/releases/tag/v1.1.0).
- [Danh sách ảnh, nhãn và số lượng từng lớp](datasets/balanced/).
- [Đáp án train/validation/test và bảng dự đoán đúng/sai của cả bốn thuật toán](answers/balanced/).
- [Confusion matrix số lượng](reports/balanced/confusion_matrices.png) · [Confusion matrix chuẩn hóa %](reports/balanced/confusion_matrices_normalized.png).
- [Báo cáo đầy đủ lượt cân bằng](reports/balanced/REPORT.md) · [So sánh trước/sau cân bằng](reports/balanced/ORIGINAL_VS_BALANCED.md).

![Confusion matrix — train cân bằng](reports/balanced/confusion_matrices.png)

Sau khi tạo `.venv` và cài `requirements.txt`, tải mô hình cân bằng và mở giao diện:

```powershell
.\vit_four_algorithms\scripts\download_models.ps1 -Balanced
.\vit_four_algorithms\scripts\web.ps1 -Balanced
```

Tải bộ ảnh và khôi phục đúng 8.020 mẫu train để huấn luyện lại:

```powershell
.\vit_four_algorithms\scripts\download_balanced_data.ps1
.\vit_four_algorithms\scripts\train.ps1 -Balanced -Output artifacts\balanced_rerun
```

Gói ảnh khoảng **1,61 GB** chỉ lưu 5.793 ảnh nguồn để tránh tải lặp. Script kiểm tra SHA-256 và tạo lại 4.222 bản sao train, cho tổng cộng 10.015 tệp đúng như thí nghiệm. Bản sao không tạo thêm ảnh độc lập; đây là giảm mẫu lớp nhiều và lặp mẫu lớp ít.

## Kết quả train gốc (đối chiếu)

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
cd .\vit_four_algorithms
..\.venv\Scripts\python.exe -m skin_vit confusion --output ..\reports
```

## Chạy giao diện trên Windows

Cần Python 3.10 trở lên. Từ thư mục gốc repository:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\vit_four_algorithms\requirements.txt
.\vit_four_algorithms\scripts\download_models.ps1
.\vit_four_algorithms\scripts\web.ps1
```

Mở **http://127.0.0.1:7862**. Giao diện có tải ảnh, chọn tự động hoặc từng thuật toán, xem điểm từng lớp, bảng so sánh, ma trận nhầm lẫn và Precision/Recall/F1 từng lớp. Mặc định tự chọn CUDA nếu có, nếu không dùng CPU; có thể chạy `.\vit_four_algorithms\scripts\web.ps1 -Device cpu`.

Mã nguồn và kết quả gọn nằm trong Git. Checkpoint ViT cùng bốn bộ phân loại nằm trong [Release v1.0.0](https://github.com/phucbeo223/MonThayNghe/releases/tag/v1.0.0), do checkpoint vượt giới hạn kích thước file GitHub. Script tải mô hình kiểm tra SHA-256 trước khi giải nén. Không cần bộ ảnh HAM10000 để chạy dự đoán với mô hình đã có.

## Huấn luyện lại trên giao diện

Giao diện DERMAViT dùng nền sáng, tông xanh y tế và khung tải tệp xanh nhạt nét đứt. Trong tab **Huấn luyện lại**:

1. Tải một ZIP có ảnh trong bảy thư mục lớp `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`; hoặc tải ảnh rời kèm CSV có `image_path`, `dx`, `lesion_id`. CSV cũng có thể đặt trong ZIP với tên `metadata.csv` hoặc `labels.csv`.
2. Chọn chỉ dùng bộ ảnh mới, hoặc bổ sung vào train của phiên bản đang dùng và giữ validation/test hiện tại. Với bộ dữ liệu mới, mỗi lớp cần ít nhất 5 nhóm độc lập; bộ chia theo nhóm xấp xỉ 60/20/20. Có thể thêm `patient_id` để giữ ảnh của cùng bệnh nhân trong một tập.
3. Bấm **Bắt đầu huấn luyện**, theo dõi tiến độ, số ảnh và nhật ký; có thể dừng lượt đang chạy.
4. Khi hoàn tất, mở **Phiên bản mô hình** ở đầu trang rồi bấm **Dùng mô hình đã chọn**. Dự đoán, bảng so sánh, biểu đồ và báo cáo cùng chuyển sang phiên bản đó.

Mỗi lượt tạo mới DT/kNN/SVM/ANN và bộ chuẩn hóa; ViT tiếp tục đóng băng. Các lượt lưu riêng tại `artifacts/retrain/`, giữ kết quả cũ. Ảnh rời cần CSV dù tải một hay nhiều ảnh; ZIP chia thư mục theo lớp không bắt buộc CSV. Nếu chỉ muốn dự đoán một ảnh, dùng tab **Phân tích ảnh**, không cần CSV.

[Chi tiết cách chuẩn bị dữ liệu và giới hạn tải lên](vit_four_algorithms/README.md). Ảnh tải lên, checkpoint, cache và kết quả train được giữ cục bộ, không đưa vào Git.

## Huấn luyện lại

Chuẩn bị thư mục chứa ba CSV `train.csv`, `validation.csv`, `test.csv`, mỗi CSV có `image_id`, `lesion_id`, `dx`, `image_path`. Đường dẫn ảnh phải tồn tại trên máy đang chạy. Các tập phải tách biệt theo tổn thương, bao gồm đủ bảy nhãn `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`.

```powershell
cd .\vit_four_algorithms
..\.venv\Scripts\python.exe -m skin_vit train --splits "D:\HAM10000\splits"
```

Tải gói mô hình trước để dùng snapshot ViT mặc định, hoặc chỉ định `--checkpoint`. Dùng `--output` cho lần chạy mới; `--overwrite` chỉ khi chủ động ghi đè kết quả cũ. Dữ liệu ảnh, cache đặc trưng và môi trường Python không được đưa lên repository.

Hướng dẫn chi tiết: [vit_four_algorithms/README.md](vit_four_algorithms/README.md).

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\vit_four_algorithms\tests -v
```

Đã kiểm tra tách tổn thương, thứ tự cache, chuẩn hóa chỉ học từ train, lưu/nạp bốn bộ phân loại và ngăn sử dụng kết quả smoke để triển khai. Bốn mô hình đã được kiểm tra suy luận trên ảnh thật; Precision/Recall/F1 được đối chiếu với các dự đoán đã lưu.

ViT kế thừa checkpoint từ thí nghiệm trước trên HAM10000; test là bộ kiểm thử nội bộ đã sử dụng trước đó, chưa phải đánh giá trên dữ liệu lâm sàng độc lập. Ứng dụng phục vụ học tập và nghiên cứu, không thay thế chẩn đoán của bác sĩ.
