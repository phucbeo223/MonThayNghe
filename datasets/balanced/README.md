# Bộ dữ liệu train cân bằng

[Tải ảnh dữ liệu và mô hình tại Release v1.1.0](https://github.com/phucbeo223/MonThayNghe/releases/tag/v1.1.0).

| Tập | Số mẫu | Ảnh nguồn khác nhau |
|---|---:|---:|
| Train | 8.020 | 3.798 |
| Validation | 1.005 | 1.005 |
| Test | 990 | 990 |

Train có 1.145–1.146 mẫu mỗi lớp, bằng giảm mẫu `nv` và lặp ảnh lớp ít. Gói ZIP chỉ lưu các ảnh nguồn; script khôi phục 4.222 tệp sao chép để tạo đúng bộ train đã dùng. Không có ảnh tổng hợp/SMOTE mới. Validation và test được giữ nguyên từ bộ chia theo tổn thương.

Từ thư mục gốc repository:

```powershell
.\vit_four_algorithms\download_balanced_data.ps1
```

Script kiểm tra SHA-256 gói ZIP, giải nén vào `data/2`, khôi phục ảnh lặp, kiểm tra hash của toàn bộ 10.015 tệp và kiểm tra không giao nhau giữa các tập theo ảnh nguồn, tổn thương và nội dung ảnh.

Các CSV trong thư mục này là bản đọc trực tiếp trên GitHub. Trong gói tải về, chúng nằm tại `data/2/splits/`; đường dẫn ảnh trong CSV được tính tương đối từ vị trí đó, nên có thể sử dụng trên máy khác. `class_counts.csv` cho biết số lượng trước/sau; `original_dataset_report.json` là thông tin nguồn của lần tạo dữ liệu ban đầu, có đường dẫn trên máy đã thực nghiệm.

Đáp án: [nhãn train/validation/test và dự đoán từng thuật toán](../../answers/balanced/). Kết quả: [báo cáo lượt cân bằng](../../reports/balanced/REPORT.md).

Nguồn ảnh và nhãn gốc: Tschandl, Philipp (2018), *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*, Harvard Dataverse, [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T). Bài báo: Tschandl, Rosendahl, Kittler (2018), *Scientific Data* 5, 180161, [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161). Ảnh và nhãn gốc giữ điều kiện sử dụng của nguồn; bản này chỉ thay đổi cách lấy mẫu train và bố trí tệp.
