"""Tab tải dữ liệu và theo dõi công việc huấn luyện nền."""

import gradio as gr
import pandas as pd

from ..config import LABELS
from .layout import card_heading, section_intro


def dataset_table(dataset):
    counts = dataset.get("class_counts", {})
    return pd.DataFrame({
        "Lớp": LABELS,
        "Train": [counts.get("train", {}).get(label, 0) for label in LABELS],
        "Validation": [counts.get("validation", {}).get(label, 0) for label in LABELS],
        "Test": [counts.get("test", {}).get(label, 0) for label in LABELS],
    })


def status_message(snapshot):
    state = snapshot["state"]
    run_id = snapshot["run_id"]
    if state == "complete":
        message = f"**Đã huấn luyện xong** · `{run_id}`. Mở **Phiên bản mô hình** ở đầu trang, chọn lượt này rồi bấm **Dùng mô hình đã chọn** để dự đoán và xem kết quả mới."
    elif state == "failed":
        error = str(snapshot.get("error", "")).strip().splitlines()
        message = "**Huấn luyện chưa thành công.** " + (error[-1] if error else "Xem nhật ký để biết chi tiết.")
    elif state == "cancelled":
        message = "**Đã dừng lượt huấn luyện.** Bạn có thể tải dữ liệu và bắt đầu một lượt mới."
    elif state == "cancelling":
        message = "**Đang dừng…** Nếu đang kiểm tra bộ dữ liệu, cần chờ bước đang xử lý kết thúc."
    else:
        message = f"**Đang huấn luyện** · `{run_id}`\n\n{snapshot['message']}"
    dataset = snapshot.get("dataset", {})
    if dataset:
        message += f"\n\nĐã nhận **{dataset['uploaded_images']}** ảnh; bỏ **{dataset['duplicate_uploads_removed']}** ảnh tải lên bị trùng và **{dataset['existing_train_duplicates_removed']}** ảnh đã có trong train."
        if not dataset.get("metadata_supplied"):
            message += "\n\nChưa có metadata tổn thương/bệnh nhân: chỉ kiểm tra được ảnh trùng nội dung. Nếu có nhiều ảnh cùng tổn thương, hãy kèm CSV có lesion_id."
    return message


def add_training_tab(controller, model_selector):
    manager = controller.training
    with gr.Tab("Huấn luyện lại"):
        gr.HTML(section_intro("DỮ LIỆU & HUẤN LUYỆN", "Huấn luyện từ bộ ảnh có nhãn", "Tải ZIP chia ảnh theo lớp hoặc nhiều ảnh kèm CSV nhãn. Mỗi lượt huấn luyện mới DT, kNN, SVM và ANN trên ViT cố định; lưu thành một phiên bản riêng."))
        with gr.Row(elem_classes=["medical-row"]):
            with gr.Column(min_width=320, elem_classes=["medical-card"]):
                gr.HTML(card_heading("01", "Chuẩn bị dữ liệu", "Thêm bộ ảnh đã có nhãn và chọn nguồn huấn luyện."))
                images = gr.File(
                    label="ZIP bộ ảnh hoặc nhiều ảnh có nhãn", file_count="multiple", type="filepath",
                    file_types=[".zip", ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"],
                    height=150, elem_id="training-images", elem_classes=["outlined-upload"],
                )
                metadata = gr.File(label="CSV nhãn (bắt buộc với ảnh rời)", file_types=[".csv"], type="filepath",
                                   height=150, elem_id="training-metadata", elem_classes=["outlined-upload"])
                mode = gr.Radio(
                    choices=[("Chỉ dùng bộ ảnh tải lên", "new"), ("Bổ sung vào train của mô hình đang dùng", "append")],
                    value="new", label="Nguồn dữ liệu huấn luyện",
                )
                device = gr.Dropdown(["auto", "cpu", "cuda"], value="auto", label="Thiết bị huấn luyện")
                with gr.Row(elem_classes=["analysis-actions"]):
                    start = gr.Button("Bắt đầu huấn luyện", variant="primary", elem_classes=["medical-primary"])
                    cancel = gr.Button("Dừng huấn luyện", interactive=False, elem_classes=["medical-secondary"])
            with gr.Column(min_width=320, elem_classes=["medical-card"]):
                gr.HTML(card_heading("02", "Theo dõi huấn luyện", "Theo dõi tiến độ và số ảnh trong từng bộ chia."))
                status = gr.Markdown("Tải bộ ảnh có nhãn để bắt đầu.", elem_id="training-status")
                progress = gr.Slider(0, 100, value=0, step=1, interactive=False, label="Tiến độ theo các bước (%)", elem_id="training-progress")
                counts = gr.Dataframe(value=dataset_table({}), interactive=False, label="Số ảnh theo lớp và bộ chia")
        with gr.Accordion("Chuẩn bị ZIP và CSV", open=False, elem_classes=["medical-accordion"]):
            gr.Markdown(
                "ZIP có ảnh nằm trong các thư mục `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`. "
                "ZIP có thể có một thư mục bao ngoài, ví dụ `bo_anh/mel/anh_01.jpg`. "
                "CSV có thể tải riêng hoặc đặt trong ZIP với tên `metadata.csv` hay `labels.csv`.\n\n"
                "```csv\nimage_path,dx,lesion_id\nmel/anh_01.jpg,mel,ton_thuong_01\nnv/anh_02.jpg,nv,ton_thuong_02\n```\n"
                "Với ảnh rời, `image_path` là tên tệp, ví dụ `anh_01.jpg`. "
                "Có thể thêm `patient_id` để giữ toàn bộ ảnh của một bệnh nhân trong cùng tập. "
                "Các ảnh cùng tổn thương phải dùng cùng `lesion_id`. Nhãn cần là nhãn thật đã xác định.\n\n"
                "**Bộ dữ liệu mới:** cần đủ bảy lớp, mỗi lớp ít nhất 5 nhóm độc lập; chia theo nhóm xấp xỉ **60% train / 20% validation / 20% test**. "
                "Đây là mức tối thiểu để chạy, không bảo đảm chất lượng mô hình. "
                "**Bổ sung dữ liệu:** chỉ thêm ảnh mới vào train, giữ validation/test hiện tại; cần bộ ảnh gốc còn trên máy.\n\n"
                "Giới hạn: **30.000 ảnh**, **40 MB/ảnh**, tổng **2 GB sau giải nén**."
            )
        with gr.Accordion("Nhật ký huấn luyện", open=False, elem_classes=["medical-accordion"]):
            log = gr.Textbox(lines=14, max_lines=22, interactive=False, show_label=False)
        run_id = gr.State("")
        published_run = gr.State("")
        timer = gr.Timer(value=2, active=False)

        def begin(files, csv_path, selected_mode, selected_device):
            try:
                with controller.lock:
                    active_output = controller.output
                identifier = manager.start(files, csv_path, active_output, selected_mode == "append", selected_device)
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from error
            return (identifier, "**Đang kiểm tra bộ ảnh và chuẩn bị dữ liệu…**", "", dataset_table({}), 0,
                    gr.Timer(value=2, active=True), gr.Button(interactive=False), gr.Button(interactive=True))

        def poll(identifier, published):
            if not identifier:
                return (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), published,
                        gr.Timer(value=2, active=False), gr.skip(), gr.skip())
            snapshot = manager.snapshot(identifier)
            finished = snapshot["state"] in {"complete", "failed", "cancelled"}
            selector = gr.skip()
            if snapshot["state"] == "complete" and identifier != published:
                selector = gr.Dropdown(choices=controller.available_runs(), value=str(manager.output_for(identifier)))
                published = identifier
            return (status_message(snapshot), snapshot["log"], dataset_table(snapshot["dataset"]), snapshot["progress"],
                    selector, published, gr.Timer(value=2, active=not finished),
                    gr.Button(interactive=finished), gr.Button(interactive=not finished and snapshot["state"] != "cancelling"))

        def stop(identifier):
            try:
                manager.cancel(identifier)
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from error
            return "**Đang gửi yêu cầu dừng huấn luyện…**"

        start.click(begin, [images, metadata, mode, device], [run_id, status, log, counts, progress, timer, start, cancel], api_name=False)
        cancel.click(stop, run_id, status, api_name=False)
        timer.tick(poll, [run_id, published_run], [status, log, counts, progress, model_selector, published_run, timer, start, cancel], queue=False, api_name=False)
    return run_id, timer
