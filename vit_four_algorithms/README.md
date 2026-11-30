# ViT + DT / kNN / SVM / ANN

Dự án riêng cho bài tập: xây dựng hệ thống có giao diện, so sánh các thuật toán đã học và chọn thuật toán tốt nhất để tích hợp. Mã và kết quả mới không ghi đè các thí nghiệm cũ.

## Chạy từ repository GitHub

Repository: https://github.com/phucbeo223/MonThayNghe

Tại thư mục gốc của bản clone:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\vit_four_algorithms\requirements.txt
.\vit_four_algorithms\download_models.ps1
.\vit_four_algorithms\web.ps1
```

`download_models.ps1` tải gói mô hình đã huấn luyện từ GitHub Release và kiểm tra SHA-256 trước khi giải nén. Gói gồm snapshot ViT, bốn bộ phân loại và kết quả đầy đủ; không cần dữ liệu ảnh gốc để dự đoán. Kết quả gọn được lưu sẵn trong `reports/` của repository. Dữ liệu HAM10000 và cache đặc trưng không đưa lên Git.

Muốn huấn luyện lại trên máy khác, chuẩn bị ba CSV `train.csv`, `validation.csv`, `test.csv` với các cột `image_id`, `lesion_id`, `dx`, `image_path`; đường dẫn ảnh phải tồn tại trên máy đó. Dùng tham số `--splits` để chỉ thư mục CSV và `--checkpoint` nếu dùng snapshot khác. Mặc định dùng checkpoint gốc khi có, nếu không sẽ dùng snapshot trong `assets/` đã tải.

## Chạy trên máy hiện tại

Mở PowerShell tại `D:\SkinCancerViT\vit_four_algorithms`:

```powershell
# Huấn luyện đủ bốn thuật toán, mỗi thuật toán thử ba cấu hình.
.\train.ps1

# Sau khi huấn luyện xong, mở giao diện.
.\web.ps1
```

Truy cập **http://127.0.0.1:7862**. Chọn ảnh, để chế độ tự động dùng mô hình tốt nhất hoặc chọn từng thuật toán để đối chiếu. Tab so sánh có kết quả thực, biểu đồ, ma trận nhầm lẫn và báo cáo tải về. Giao diện chỉ chạy trên máy, không tạo liên kết công khai.

Bảng so sánh hiển thị Accuracy, Precision macro, Recall macro, Macro-F1, Weighted-F1 và Balanced Accuracy trên test, cùng Macro-F1 validation dùng để chọn mô hình. Chọn thuật toán để xem thêm Precision/Recall/F1 và số ảnh của từng lớp. Macro là trung bình đều giữa bảy lớp; weighted tính theo số ảnh mỗi lớp. Balanced Accuracy bằng Recall macro trong bài toán đa lớp này. Báo cáo Markdown có đầy đủ các chỉ số; mỗi mô hình có thêm `evaluation/<thuật toán>/classification_report.csv`.

Ma trận nhầm lẫn được xuất thành PNG số lượng và PNG chuẩn hóa theo hàng cho từng thuật toán, cùng hai ảnh tổng hợp bốn mô hình. Hàng là nhãn thật, cột là nhãn dự đoán; đường chéo bản chuẩn hóa là Recall từng lớp. Các ảnh tự sinh khi huấn luyện và có sẵn trong `reports/` trên GitHub. Có thể xuất lại từ CSV, không cần chạy lại mô hình:

```powershell
# Từ thư mục gốc repository đã clone:
.\.venv\Scripts\python.exe .\vit_four_algorithms\export_confusion_matrices.py --output .\reports
```

Launcher tự dùng `..\.venv\Scripts\python.exe`. Nếu dùng môi trường mới, cài `requirements.txt` và PyTorch tương thích GPU. Tham số đường dẫn, seed, workers và thiết bị có trong `python train.py --help`.

```powershell
# Kiểm tra nhanh toàn bộ pipeline; kết quả riêng, không dùng để triển khai.
.\train.ps1 -Smoke

# Chỉ chạy lại một kết quả đã hoàn tất khi chủ động yêu cầu ghi đè.
.\train.ps1 -Overwrite

# Thiết bị và cổng khác.
.\web.ps1 -Port 7863 -Device cpu
```

## Thử bộ train đã cân bằng

Trên máy đã có bộ `data/2/splits`, dùng:

```powershell
.\train.ps1 -Balanced
.\web.ps1 -Balanced
```

Tải mô hình cân bằng đã huấn luyện từ Release v1.1.0 để dự đoán mà không cần bộ ảnh:

```powershell
.\download_models.ps1 -Balanced
.\web.ps1 -Balanced
```

Tải ảnh dữ liệu cân bằng và khôi phục các bản sao train:

```powershell
.\download_balanced_data.ps1
```

Gói dữ liệu khoảng 1,61 GB chỉ chứa ảnh nguồn; `restore_balanced_data.py` tạo lại các bản sao từ manifest, kiểm tra SHA-256 của toàn bộ ảnh và kiểm tra bộ chia. Sau khi tải mô hình có sẵn, muốn huấn luyện thêm một lượt mới hãy dùng `python train.py --balanced --output artifacts/balanced_rerun` để lưu riêng.

Nhãn đáp án, dự đoán từng thuật toán và cờ đúng/sai nằm trong `answers/balanced/` ở repository. Báo cáo và ảnh confusion matrix nằm trong `reports/balanced/`.

Sau khi chạy xong, xuất bảng đối chiếu với lượt train gốc bằng `python compare_training_runs.py`. Báo cáo nằm ở `artifacts/balanced/ORIGINAL_VS_BALANCED.md`.

Kết quả riêng nằm tại `artifacts/balanced/`; kết quả train gốc tại `artifacts/full/` được giữ lại. Bộ `data/2` có 8.020 mẫu train, mỗi lớp 1.145–1.146 mẫu; gồm 3.798 ảnh nguồn và 4.222 bản sao. Đây là giảm mẫu lớp nhiều và lặp ảnh lớp ít, không phải SMOTE hay ảnh tăng cường mới. Validation/test vẫn là 1.005/990 ảnh của bộ chia ban đầu.

Nếu đã có cache từ lần chạy gốc, có thể chạy `python prepare_balanced_cache.py` trước để kiểm tra SHA-256 của từng ảnh sao chép và ánh xạ đúng đặc trưng ViT đã lưu. Chỉ tái sử dụng khi nội dung ảnh, checkpoint, nhãn và tập dữ liệu gốc khớp. ViT tiếp tục đóng băng hoàn toàn; bốn bộ phân loại được huấn luyện lại từ đầu với cùng ba cấu hình mỗi thuật toán.

## Phương pháp

1. Kế thừa checkpoint `results/benchmark_70train_30frozen/vit_base_patch16_224/best_model.pth` của dự án gốc. Sao chép snapshot theo SHA-256 vào `assets/`, không sửa checkpoint gốc, không tải trọng số từ Internet.
2. Bỏ đầu phân loại cũ, đóng băng **toàn bộ** ViT; lấy vector CLS 768 chiều. Xử lý ảnh RGB 224×224, chuẩn hóa ImageNet, FP32; dùng cùng quy trình cho trích xuất và giao diện.
3. Giữ bộ chia `results/ham10000/data/`: 8.020 train, 1.005 validation, 990 test. Kiểm tra image_id, lesion_id và đường dẫn ảnh không giao nhau. Dùng ảnh train gốc, không dùng bản nhân bản trong `data/2`.
4. Mỗi bộ phân loại có StandardScaler riêng, chỉ fit từ train. Huấn luyện DT, kNN, SVM–RBF, ANN–MLP trên cùng đặc trưng và cùng dữ liệu. Không cập nhật ViT, không fit scaler bằng validation/test, không cân bằng lại dữ liệu.
5. Mỗi thuật toán thử ba cấu hình, chọn cấu hình bằng **Macro-F1 validation**; sau đó chọn thuật toán cũng bằng chỉ số này. Bằng điểm thì giữ cấu hình/thuật toán xuất hiện trước. ANN chạy tối đa 200 vòng, có thể dừng theo loss train; không chia thêm validation ngẫu nhiên bên trong.
6. Sau khi đã cố định mô hình được chọn mới đánh giá test cho cả bốn. Không chọn lại thuật toán bằng điểm test. Không refit lên train+validation để giữ đúng mô hình đã đánh giá.

SVM xuất **decision score, không phải xác suất**. DT, kNN, MLP xuất xác suất đầu ra chưa hiệu chỉnh; không được diễn giải là độ chắc chắn y khoa. Thời gian `classifier_ms_per_image` chỉ tính bộ phân loại trên đặc trưng, chưa gồm xử lý ảnh/ViT. Giao diện hiển thị riêng thời gian ViT + bộ phân loại cho ảnh đang phân tích.

ViT đã được huấn luyện/chọn checkpoint trong thí nghiệm trước, vì vậy đây là so sánh các bộ phân loại **trên một biểu diễn cố định đã học**, không phải so sánh độc lập toàn bộ thuật toán từ ảnh thô. Test là bộ kiểm thử nội bộ đã sử dụng trước đây; không phải dữ liệu lâm sàng bên ngoài. Có lesion_id để chống trùng tổn thương, không có patient_id để xác nhận tách theo bệnh nhân.

## Kết quả và cấu trúc

```text
vit_four_algorithms/
  core.py             # ViT, dữ liệu, bốn thuật toán, suy luận
  train.py            # Huấn luyện, chọn mô hình, báo cáo
  app.py              # Giao diện Gradio tiếng Việt
  train.ps1 / web.ps1  # Launcher Windows
  assets/             # Snapshot checkpoint ViT, sinh khi chạy
  artifacts/
    cache/            # Đặc trưng theo hash checkpoint và ảnh
    full/
      models/         # DT.joblib, kNN.joblib, SVM.joblib, ANN.joblib
      splits/         # Danh sách ảnh của lần chạy
      evaluation/     # Metrics, classification report, confusion matrix, predictions
      comparison.csv / comparison.png / REPORT.md
      search_results.csv / selection.json / protocol.json / manifest.json
    smoke/            # Kiểm thử nhanh, tách riêng kết quả thật
```

Cache tự thay đổi khi checkpoint, thứ tự mẫu, nhãn, kích thước hoặc thời gian sửa ảnh thay đổi. Snapshot ViT và các mô hình được kiểm tra SHA-256 khi giao diện nạp. Chỉ dùng file joblib cục bộ do dự án tạo, không nạp file mô hình không rõ nguồn gốc.

Các đầu ra lớn và checkpoint được bỏ qua trong Git. Muốn chuyển dự án sang máy khác để **dự đoán**, sao chép cả thư mục, gồm `assets/` và `artifacts/full/`, rồi cài môi trường. Muốn **huấn luyện lại**, cần dữ liệu ảnh và CSV; đổi đường dẫn bằng `--splits`/`--checkpoint` nếu cần.

Kiểm tra chức năng:

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Ứng dụng phục vụ học tập và nghiên cứu, hỗ trợ phân loại ảnh, không thay thế chẩn đoán của bác sĩ.
