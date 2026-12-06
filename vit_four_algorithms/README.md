# ViT + DT / kNN / SVM / ANN

Dự án riêng cho bài tập: xây dựng hệ thống có giao diện, so sánh các thuật toán đã học và chọn thuật toán tốt nhất để tích hợp. Mã và kết quả mới không ghi đè các thí nghiệm cũ.

## Chạy từ repository GitHub

Repository: https://github.com/phucbeo223/MonThayNghe

Tại thư mục gốc của bản clone:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\vit_four_algorithms\requirements.txt
.\vit_four_algorithms\scripts\download_models.ps1
.\vit_four_algorithms\scripts\web.ps1
```

`download_models.ps1` tải gói mô hình đã huấn luyện từ GitHub Release và kiểm tra SHA-256 trước khi giải nén. Gói gồm snapshot ViT, bốn bộ phân loại và kết quả đầy đủ; không cần dữ liệu ảnh gốc để dự đoán. Kết quả gọn được lưu sẵn trong `reports/` của repository. Dữ liệu HAM10000 và cache đặc trưng không đưa lên Git.

Muốn huấn luyện lại trên máy khác, chuẩn bị ba CSV `train.csv`, `validation.csv`, `test.csv` với các cột `image_id`, `lesion_id`, `dx`, `image_path`; đường dẫn ảnh phải tồn tại trên máy đó. Dùng tham số `--splits` để chỉ thư mục CSV và `--checkpoint` nếu dùng snapshot khác. Mặc định dùng checkpoint gốc khi có, nếu không sẽ dùng snapshot trong `assets/` đã tải.

## Chạy trên máy hiện tại

Mở PowerShell tại `D:\SkinCancerViT\vit_four_algorithms`:

```powershell
# Huấn luyện đủ bốn thuật toán, mỗi thuật toán thử ba cấu hình.
.\scripts\train.ps1

# Sau khi huấn luyện xong, mở giao diện.
.\scripts\web.ps1
```

Truy cập **http://127.0.0.1:7862**. Chọn ảnh, để chế độ tự động dùng mô hình tốt nhất hoặc chọn từng thuật toán để đối chiếu. Tab so sánh có kết quả thực, biểu đồ, ma trận nhầm lẫn và báo cáo tải về. Giao diện chỉ chạy trên máy, không tạo liên kết công khai.

Bảng so sánh hiển thị Accuracy, Precision macro, Recall macro, Macro-F1, Weighted-F1 và Balanced Accuracy trên test, cùng Macro-F1 validation dùng để chọn mô hình. Chọn thuật toán để xem thêm Precision/Recall/F1 và số ảnh của từng lớp. Macro là trung bình đều giữa bảy lớp; weighted tính theo số ảnh mỗi lớp. Balanced Accuracy bằng Recall macro trong bài toán đa lớp này. Báo cáo Markdown có đầy đủ các chỉ số; mỗi mô hình có thêm `evaluation/<thuật toán>/classification_report.csv`.

Ma trận nhầm lẫn được xuất thành PNG số lượng và PNG chuẩn hóa theo hàng cho từng thuật toán, cùng hai ảnh tổng hợp bốn mô hình. Hàng là nhãn thật, cột là nhãn dự đoán; đường chéo bản chuẩn hóa là Recall từng lớp. Các ảnh tự sinh khi huấn luyện và có sẵn trong `reports/` trên GitHub. Có thể xuất lại từ CSV, không cần chạy lại mô hình:

```powershell
# Chạy tại vit_four_algorithms
..\.venv\Scripts\python.exe -m skin_vit confusion --output ..\reports
```

Launcher tự dùng `..\.venv\Scripts\python.exe`. Nếu dùng môi trường mới, cài `requirements.txt` và PyTorch tương thích GPU. Tham số đường dẫn, seed, workers và thiết bị có trong `python -m skin_vit train --help`.

## Huấn luyện lại từ ảnh tải lên

Mở tab **Huấn luyện lại** trên giao diện. Tải **một ZIP** có các thư mục `akiec/`, `bcc/`, `bkl/`, `df/`, `mel/`, `nv/`, `vasc/`; hoặc tải **nhiều ảnh rời kèm CSV nhãn**. Ảnh dùng để huấn luyện phải có nhãn đúng đã xác định.

CSV cần các cột `image_path`, `dx`, `lesion_id`. Với ZIP, `image_path` là đường dẫn tương đối trong ZIP; với ảnh rời, dùng tên tệp. Có thể tải CSV riêng hoặc đặt `metadata.csv`/`labels.csv` trong ZIP. Các ảnh cùng tổn thương phải dùng cùng `lesion_id`; có thể thêm `patient_id` để giữ toàn bộ ảnh của cùng bệnh nhân trong một tập, và `image_id` để đối chiếu mã ảnh nguồn.

```csv
image_path,dx,lesion_id
mel/anh_01.jpg,mel,ton_thuong_01
nv/anh_02.jpg,nv,ton_thuong_02
```

- **Chỉ dùng bộ ảnh tải lên:** cần đủ bảy lớp, mỗi lớp ít nhất 5 nhóm độc lập. Chia theo nhóm xấp xỉ 60% train, 20% validation, 20% test. Mức tối thiểu này chỉ đủ để chạy, không bảo đảm chất lượng. Có thể cần thêm nhóm nếu một bệnh nhân có nhiều lớp hoặc phân bố nhóm quá lệch.
- **Bổ sung vào train của mô hình đang dùng:** thêm ảnh mới vào train, giữ validation/test. Bộ ảnh của phiên bản đang dùng phải còn tồn tại trên máy. Ảnh mới trùng nội dung, mã nguồn, tổn thương hoặc bệnh nhân với tập giữ lại bị từ chối; ảnh đã có trong train được bỏ qua nếu cùng nhãn.

Ảnh trùng nội dung trong bộ tải lên chỉ giữ một bản; ảnh giống nhau nhưng khác nhãn bị từ chối. Nếu chỉ có thư mục nhãn, không có metadata, hệ thống chỉ chống trùng nội dung bằng SHA-256, chưa xác nhận tách theo tổn thương/bệnh nhân. ZIP được kiểm tra đường dẫn, ảnh hỏng và giới hạn dung lượng: 30.000 ảnh, 40 MB/ảnh, tổng 2 GB sau giải nén.

Bấm **Bắt đầu huấn luyện** để chạy nền, xem tiến độ, số ảnh và nhật ký. Có thể bấm **Dừng huấn luyện**. Mỗi lượt lưu riêng tại `artifacts/retrain/<mã_lượt>/`, gồm bộ ảnh, CSV chia tập, bốn mô hình và báo cáo. Toàn bộ bốn bộ chuẩn hóa và bộ phân loại được fit mới; ViT vẫn đóng băng, không tiếp tục học từ các bộ phân loại cũ. Lượt mới vẫn chọn cấu hình và thuật toán bằng validation Macro-F1 rồi mới đánh giá test.

Khi hoàn tất, phiên bản mới xuất hiện trong danh sách đầu trang. Bấm **Dùng mô hình đã chọn** để nạp mô hình mới và cập nhật đồng thời bảng so sánh, biểu đồ, báo cáo và ma trận nhầm lẫn. Kết quả cũ vẫn được giữ lại và có thể chọn lại trong danh sách. Lượt lỗi, bị dừng hoặc chưa hoàn tất không được dùng để dự đoán.

Đây là huấn luyện lại **DT/kNN/SVM/ANN trên đặc trưng ViT cố định**, không phải khởi tạo và huấn luyện toàn bộ ViT từ đầu. Checkpoint ViT được kế thừa nên chưa xác lập tính độc lập giữa bộ ảnh tải lên và dữ liệu đã dùng để học checkpoint.

```powershell
# Kiểm tra nhanh toàn bộ pipeline; kết quả riêng, không dùng để triển khai.
.\scripts\train.ps1 -Smoke

# Chỉ chạy lại một kết quả đã hoàn tất khi chủ động yêu cầu ghi đè.
.\scripts\train.ps1 -Overwrite

# Thiết bị và cổng khác.
.\scripts\web.ps1 -Port 7863 -Device cpu
```

## Thử bộ train đã cân bằng

Trên máy đã có bộ `data/2/splits`, dùng:

```powershell
.\scripts\train.ps1 -Balanced
.\scripts\web.ps1 -Balanced
```

Tải mô hình cân bằng đã huấn luyện từ Release v1.1.0 để dự đoán mà không cần bộ ảnh:

```powershell
.\scripts\download_models.ps1 -Balanced
.\scripts\web.ps1 -Balanced
```

Tải ảnh dữ liệu cân bằng và khôi phục các bản sao train:

```powershell
.\scripts\download_balanced_data.ps1
```

Gói dữ liệu khoảng 1,61 GB chỉ chứa ảnh nguồn; `python -m skin_vit restore` tạo lại các bản sao từ manifest, kiểm tra SHA-256 của toàn bộ ảnh và kiểm tra bộ chia. Sau khi tải mô hình có sẵn, muốn huấn luyện thêm một lượt mới hãy dùng `python -m skin_vit train --balanced --output artifacts/balanced_rerun` để lưu riêng.

Nhãn đáp án, dự đoán từng thuật toán và cờ đúng/sai nằm trong `answers/balanced/` ở repository. Báo cáo và ảnh confusion matrix nằm trong `reports/balanced/`.

Sau khi chạy xong, xuất bảng đối chiếu với lượt train gốc bằng `python -m skin_vit compare`. Báo cáo nằm ở `artifacts/balanced/ORIGINAL_VS_BALANCED.md`.

Kết quả riêng nằm tại `artifacts/balanced/`; kết quả train gốc tại `artifacts/full/` được giữ lại. Bộ `data/2` có 8.020 mẫu train, mỗi lớp 1.145–1.146 mẫu; gồm 3.798 ảnh nguồn và 4.222 bản sao. Đây là giảm mẫu lớp nhiều và lặp ảnh lớp ít, không phải SMOTE hay ảnh tăng cường mới. Validation/test vẫn là 1.005/990 ảnh của bộ chia ban đầu.

Nếu đã có cache từ lần chạy gốc, có thể chạy `python -m skin_vit cache` trước để kiểm tra SHA-256 của từng ảnh sao chép và ánh xạ đúng đặc trưng ViT đã lưu. Chỉ tái sử dụng khi nội dung ảnh, checkpoint, nhãn và tập dữ liệu gốc khớp. ViT tiếp tục đóng băng hoàn toàn; bốn bộ phân loại được huấn luyện lại từ đầu với cùng ba cấu hình mỗi thuật toán.

## Đánh giá lại mô hình đã lưu

`python -m skin_vit evaluate` chạy lại suy luận từ toàn bộ ảnh validation/test cho cả bốn mô hình của lượt gốc và lượt cân bằng. Script không huấn luyện lại và không lấy đặc trưng từ cache cũ. Nó kiểm tra SHA-256 của checkpoint, bộ phân loại, CSV chia tập và từng ảnh; đối chiếu tập giữ lại và số dự đoán khác với kết quả đã lưu.

Cần có đầy đủ `artifacts/full/`, `artifacts/balanced/` và bộ ảnh cân bằng. Đường dẫn `split_source` trong `artifacts/balanced/protocol.json` phải trỏ đến bộ chia của chính lượt huấn luyện đó, với đường dẫn ảnh còn hợp lệ. Script yêu cầu CSV có `source_image_id` và `sha256`. Mỗi lần đánh giá dùng một thư mục đầu ra mới:

```powershell
# Chạy tại vit_four_algorithms, trong Terminal của VS Code hoặc PowerShell.
..\.venv\Scripts\python.exe -m skin_vit evaluate --output .\artifacts\balanced_evaluation_new
```

Đầu ra có `comparison.csv`, `evaluation_summary.json` và dự đoán, classification report, confusion matrix cho từng mô hình. Lượt kiểm tra ngày 02/12/2026 dùng 1.005 ảnh validation và 990 ảnh test; dự đoán test của cả tám mô hình khớp hoàn toàn kết quả đã lưu.

## Thử cho toàn bộ ViT học thêm

`python -m skin_vit finetune` là một thí nghiệm riêng: cập nhật toàn bộ ViT-B/16 và đầu tuyến tính bảy lớp. Tổng cộng **85.804.039 tham số được cập nhật**, thay vì giữ nguyên 85.798.656 tham số của bộ trích đặc trưng rồi huấn luyện DT/kNN/SVM/MLP. Kết quả bốn bộ phân loại ở trên vẫn thuộc phương án ViT đóng băng.

Cần CUDA, checkpoint ViT và bộ ảnh cân bằng đúng với `artifacts/balanced/protocol.json`. CSV của bộ chia phải có `sha256`; script kiểm tra nội dung ảnh trước khi train. Mặc định dùng tối đa **30 epoch**, AdamW, learning rate **0,00001**, weight decay **0,0001**, seed **42**, batch **2** và tích lũy **8 bước**, tương đương batch hiệu dụng **16 ảnh**.

```powershell
# Chạy tại vit_four_algorithms; luôn dùng thư mục output mới.
..\.venv\Scripts\python.exe -m skin_vit finetune --output .\artifacts\vit_finetune_new --epochs 30 --patience 5 --min-delta 0.002 --batch-size 2 --accumulation 8
```

Sau mỗi epoch, script đánh giá Macro-F1 validation. Dừng nếu 5 epoch liên tiếp không vượt mốc cải thiện đáng kể hơn 0,002, tương đương 0,2 điểm phần trăm. Checkpoint có Macro-F1 validation cao nhất được giữ lại, kể cả checkpoint khởi đầu ở epoch 0. Test chỉ được đánh giá sau khi đã chốt checkpoint.

Theo dõi bằng `status.json`, `history.csv` và log Terminal. `verified_first_update.json` xác nhận trọng số backbone và đầu phân loại thực sự thay đổi. Khi hoàn tất, script ghi `result.json`, `predictions.csv`, `classification_report.json`, `confusion_matrix.csv` và `training_curves.png`. Script chưa hỗ trợ tiếp tục giữa một epoch; lần chạy lại cần output mới. Không tự dùng checkpoint fine-tuning này cho giao diện bốn bộ phân loại.

Lượt thử trên RTX 4050 6 GB ngày 02/12/2026 **chưa hoàn tất do thiếu bộ nhớ GPU**, chưa có kết quả test để kết luận hiệu quả fine-tuning. Batch nhỏ và gradient checkpointing giúp giảm bộ nhớ nhưng không bảo đảm đủ VRAM khi chạy cùng ứng dụng khác. Có thể chạy demo bốn thuật toán trên CPU bằng `.\scripts\web.ps1 -Balanced -Device cpu` để nhường GPU cho huấn luyện.

## Phương pháp

1. Kế thừa checkpoint `results/benchmark_70train_30frozen/vit_base_patch16_224/best_model.pth` của dự án gốc. Sao chép snapshot theo SHA-256 vào `assets/`, không sửa checkpoint gốc, không tải trọng số từ Internet.
2. Bỏ đầu phân loại cũ, đóng băng **toàn bộ** ViT; lấy vector CLS 768 chiều. Xử lý ảnh RGB 224×224, chuẩn hóa ImageNet, FP32; dùng cùng quy trình cho trích xuất và giao diện.
3. Giữ bộ chia `results/ham10000/data/`: 8.020 train, 1.005 validation, 990 test. Kiểm tra image_id, lesion_id và đường dẫn ảnh không giao nhau. Dùng ảnh train gốc, không dùng bản nhân bản trong `data/2`.
4. Mỗi bộ phân loại có StandardScaler riêng, chỉ fit từ train. Huấn luyện DT, kNN, SVM–RBF, ANN–MLP trên cùng đặc trưng và cùng dữ liệu. Không cập nhật ViT, không fit scaler bằng validation/test, không cân bằng lại dữ liệu.
5. Mỗi thuật toán thử ba cấu hình, chọn cấu hình bằng **Macro-F1 validation**; sau đó chọn thuật toán cũng bằng chỉ số này. Bằng điểm thì giữ cấu hình/thuật toán xuất hiện trước. ANN chạy tối đa 200 vòng, có thể dừng theo loss train; không chia thêm validation ngẫu nhiên bên trong.
6. Sau khi đã cố định mô hình được chọn mới đánh giá test cho cả bốn. Không chọn lại thuật toán bằng điểm test. Không refit lên train+validation để giữ đúng mô hình đã đánh giá.

Giao diện hiển thị **Xác suất ước lượng (%)** của bảy lớp cho từng ảnh, sắp giảm dần và lấy lớp đứng đầu làm tiêu đề. DT, kNN và MLP dùng `predict_proba()`. Với SVM, sau khi chốt cấu hình, dự án học một mô hình hồi quy logistic đa lớp từ bảy điểm quyết định và nhãn thật của tập validation. Trên ảnh mới, mô hình này trả về phân bố xác suất. Các hệ số được lưu theo đúng phiên bản SVM, trong manifest của lượt mới hoặc đi kèm mã nguồn cho hai gói mô hình đã phát hành. Xác suất được làm tròn đến hai chữ số khi hiển thị.

Các báo cáo so sánh thuật toán vẫn chấm nhãn do `pipeline.predict()` trả về. Với SVM, lớp có xác suất cao nhất sau hiệu chỉnh có thể khác nhãn bỏ phiếu trong báo cáo. Chỉ số `classifier_ms_per_image` trong báo cáo đo riêng bước phân loại trên đặc trưng. Giao diện đo cả ViT và bước phân loại.

ViT đã được huấn luyện/chọn checkpoint trong thí nghiệm trước, vì vậy đây là so sánh các bộ phân loại **trên một biểu diễn cố định đã học**, không phải so sánh độc lập toàn bộ thuật toán từ ảnh thô. Test là bộ kiểm thử nội bộ đã sử dụng trước đây; không phải dữ liệu lâm sàng bên ngoài. Có lesion_id để chống trùng tổn thương, không có patient_id để xác nhận tách theo bệnh nhân.

## Kết quả và cấu trúc

```text
vit_four_algorithms/
  scripts/            # Lệnh PowerShell để chạy dự án và tải dữ liệu
  skin_vit/
    __main__.py       # python -m skin_vit --help
    config.py         # Nhãn lớp, kiến trúc, đường dẫn mặc định
    files.py          # SHA-256 và ghi JSON
    data/             # Đọc ảnh, bộ chia, đặc trưng, cache, dữ liệu cân bằng
    models/
      vit.py          # Nạp và đóng băng ViT
      decision_tree.py / knn.py / svm.py / ann.py  # Mỗi thuật toán một file
      classifiers.py  # Ghép StandardScaler và bộ phân loại
      scores.py       # Xác suất và decision score
      predictor.py    # Dự đoán ảnh mới bằng mô hình đã lưu
    training/         # Chuẩn bị → trích đặc trưng → chọn mô hình → đánh giá
    evaluation/       # Chỉ số, báo cáo, biểu đồ và so sánh thí nghiệm
    ui/               # Bố cục, xử lý sự kiện, bảng và CSS giao diện
    experiments/      # Thí nghiệm full fine-tuning ViT riêng
    README.md         # Bản đồ code và thứ tự đọc khi bảo vệ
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

Code chính đã được tách theo chức năng; xem [bản đồ code](skin_vit/README.md).
Chạy `python -m skin_vit --help` trong thư mục dự án để xem tất cả lệnh.

Cache tự thay đổi khi checkpoint, thứ tự mẫu, nhãn, kích thước hoặc thời gian sửa ảnh thay đổi. Snapshot ViT và các mô hình được kiểm tra SHA-256 khi giao diện nạp. Chỉ dùng file joblib cục bộ do dự án tạo, không nạp file mô hình không rõ nguồn gốc.

Các đầu ra lớn và checkpoint được bỏ qua trong Git. Muốn chuyển dự án sang máy khác để **dự đoán**, sao chép cả thư mục, gồm `assets/` và `artifacts/full/`, rồi cài môi trường. Muốn **huấn luyện lại**, cần dữ liệu ảnh và CSV; đổi đường dẫn bằng `--splits`/`--checkpoint` nếu cần.

Kiểm tra chức năng:

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Ứng dụng phục vụ học tập và nghiên cứu, hỗ trợ phân loại ảnh, không thay thế chẩn đoán của bác sĩ.
