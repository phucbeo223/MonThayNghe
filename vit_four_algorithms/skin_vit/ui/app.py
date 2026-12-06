"""Bố cục các tab và thành phần giao diện Gradio."""

import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from pathlib import Path
import gradio as gr
import pandas as pd

from ..config import ALGORITHMS, DEFAULT_OUTPUT
from ..models.predictor import RESULT_COLUMNS
from .controller import AppController
from .layout import CLASS_CARDS_HTML, EMPTY_RESULT, FOOTER_HTML, HEADER_HTML, WORKFLOW_HTML, card_heading, section_intro
from .retraining import add_training_tab
from .style import CSS, medical_theme
from .tables import comparison_table


# Tao cac tab Gradio va noi cac thao tac tren giao dien voi ham xu ly tuong ung.
def create_app(output=DEFAULT_OUTPUT, device="auto", training_root=None):
    output = Path(output).resolve()
    controller = AppController(output, device, training_root)
    with gr.Blocks(
        title="DERMAViT · Phân tích hình ảnh da", css=CSS, theme=medical_theme(),
        analytics_enabled=False,
    ) as app:
        gr.HTML(HEADER_HTML, elem_id="medical-header")
        active_model = gr.Markdown(controller.active_description(), elem_id="active-model")
        versions = controller.available_runs()
        with gr.Accordion("Phiên bản mô hình", open=False, elem_id="model-panel"):
            with gr.Row(elem_classes=["model-controls"]):
                model_selector = gr.Dropdown(choices=versions, value=versions[0][1] if versions else None, label="Chọn phiên bản", scale=3)
                refresh_models = gr.Button("Làm mới danh sách", scale=1)
                use_model = gr.Button("Dùng mô hình đã chọn", scale=1, variant="primary")
        with gr.Tab("Phân tích ảnh"):
            with gr.Row(elem_classes=["medical-row"]):
                with gr.Column(scale=5, min_width=320, elem_classes=["medical-card"]):
                    gr.HTML(card_heading("01", "Tải ảnh tổn thương", "Chọn ảnh rõ nét của vùng da cần phân tích."))
                    image = gr.Image(type="pil", sources=["upload"], label="Ảnh tổn thương da", show_label=False,
                                     height=275, elem_id="image-upload")
                    gr.HTML('<p class="upload-hint">Chọn ảnh hoặc kéo thả vào khung phía trên · JPG, PNG và các định dạng ảnh thông dụng.</p>')
                    choice = gr.Dropdown(
                        ["Tự động — mô hình tốt nhất"] + ALGORITHMS,
                        value="Tự động — mô hình tốt nhất", label="Thuật toán phân loại",
                    )
                    with gr.Row(elem_classes=["analysis-actions"]):
                        submit = gr.Button("Phân tích ảnh", variant="primary", interactive=controller.ready,
                                           scale=3, elem_classes=["medical-primary"])
                        clear = gr.ClearButton([image], value="Xóa ảnh", scale=1, elem_classes=["medical-secondary"])
                with gr.Column(scale=6, min_width=320, elem_classes=["medical-card"]):
                    gr.HTML(card_heading("02", "Kết quả phân tích", "Đối chiếu nhóm tổn thương và xác suất theo lớp."))
                    result = gr.Markdown(EMPTY_RESULT, elem_id="prediction-result")
                    scores = gr.Dataframe(
                        headers=RESULT_COLUMNS, datatype=["str", "str", "number"],
                        label="Phân bố xác suất theo lớp", interactive=False, elem_id="class-scores",
                    )
            gr.HTML('<div class="medical-footnote"><strong>Phạm vi sử dụng</strong><span>Ứng dụng phục vụ học tập và nghiên cứu phân loại hình ảnh da. Đọc kết quả cùng nguồn dữ liệu và báo cáo của phiên bản đang dùng.</span></div>')
            submit.click(controller.predict, [image, choice], [result, scores], concurrency_limit=1, api_name="predict")
            clear.click(lambda: (EMPTY_RESULT, pd.DataFrame(columns=RESULT_COLUMNS)), outputs=[result, scores], api_name=False)
        with gr.Tab("So sánh thuật toán"):
            gr.HTML(section_intro("ĐÁNH GIÁ MÔ HÌNH", "So sánh hiệu quả phân loại", "Đối chiếu bốn thuật toán trên cùng bộ dữ liệu. Mô hình được chọn theo Macro-F1 validation; tập test dùng để báo cáo sau khi chọn."))
            with gr.Group(elem_classes=["medical-card"]):
                comparison = gr.Dataframe(value=comparison_table(output), interactive=False, label="Kết quả thực nghiệm")
                plot = gr.Image(value=str(output / "comparison.png") if (output / "comparison.png").exists() else None,
                                label="Macro-F1 validation và test", interactive=False, visible=(output / "comparison.png").exists())
                files = [str(output / name) for name in ("comparison.csv", "REPORT.md", "protocol.json", "search_results.csv") if (output / name).exists()]
                reports = gr.File(value=files or None, label="Tải báo cáo", interactive=False, visible=bool(files))
            with gr.Accordion("Cách đọc các chỉ số", open=False, elem_classes=["medical-accordion"]):
                gr.Markdown("**Precision, Recall và F1 macro** là trung bình đều giữa bảy lớp. **Weighted-F1** tính theo số ảnh mỗi lớp. Balanced Accuracy bằng Recall macro trong bài toán đa lớp này. Thời gian trong bảng chỉ tính bộ phân loại, chưa gồm ViT. Có thể cuộn ngang để xem đủ chỉ số.")
            with gr.Group(elem_classes=["medical-card"]):
                gr.HTML(card_heading("01", "Chi tiết từng thuật toán", "Xem ma trận nhầm lẫn và hiệu quả theo nhóm tổn thương."))
                cm_choice = gr.Dropdown(ALGORITHMS, value="DT", label="Xem chi tiết thuật toán")
                matrix = gr.Dataframe(value=controller.confusion("DT"), interactive=False, label="Hàng: nhãn thật · Cột: dự đoán · Đơn vị: số ảnh")
                per_class = gr.Dataframe(value=controller.classification("DT"), interactive=False, label="Precision / Recall / F1 theo từng lớp và trung bình")
            cm_choice.change(controller.confusion, cm_choice, matrix, api_name="confusion_matrix")
            cm_choice.change(controller.classification, cm_choice, per_class, api_name="classification_report")
        run_state, training_timer = add_training_tab(controller, model_selector)
        with gr.Tab("Thông tin dự án"):
            gr.HTML(section_intro("VỀ DERMAViT", "Từ hình ảnh đến kết quả phân loại", "Một quy trình thống nhất để trích đặc trưng ảnh, đối chiếu thuật toán và theo dõi kết quả nghiên cứu."))
            gr.HTML(WORKFLOW_HTML)
            gr.HTML('<h2 class="subheading">Bảy nhóm tổn thương</h2>' + CLASS_CARDS_HTML)
            with gr.Accordion("Phương pháp và nguồn dữ liệu", open=False, elem_classes=["medical-accordion"]):
                gr.Markdown(
                    "Bốn bộ phân loại dùng cùng train/validation/test. Bộ chuẩn hóa chỉ học từ train. "
                    "Không cập nhật trọng số ViT trong thí nghiệm này.\n\n"
                    "ViT được kế thừa từ thí nghiệm trước trên HAM10000; đây là so sánh các bộ phân loại "
                    "trên đặc trưng đã học. Tab Huấn luyện lại cho phép dùng bộ ảnh có nhãn mới; "
                    "xem nguồn dữ liệu và bộ chia trong báo cáo của phiên bản đang dùng."
                )

        gr.HTML(FOOTER_HTML)

        def refresh_versions(selected):
            choices = controller.available_runs()
            values = [value for _, value in choices]
            return gr.Dropdown(choices=choices, value=selected if selected in values else values[0] if values else None)

        def activate_version(selected, algorithm):
            try:
                controller.activate(selected)
                table, image_path, downloads, confusion, classes = controller.result_views(algorithm)
            except (ValueError, OSError, RuntimeError, KeyError) as error:
                raise gr.Error(f"Không thể nạp phiên bản mô hình: {error}") from error
            return (controller.active_description(), gr.Button(interactive=True), table,
                    gr.Image(value=image_path, visible=image_path is not None),
                    gr.File(value=downloads or None, visible=bool(downloads)), confusion, classes,
                    "**Đã đổi phiên bản mô hình.**\n\n" + EMPTY_RESULT, pd.DataFrame(columns=RESULT_COLUMNS))

        refresh_models.click(refresh_versions, model_selector, model_selector, api_name=False)
        use_model.click(activate_version, [model_selector, cm_choice],
                        [active_model, submit, comparison, plot, reports, matrix, per_class, result, scores],
                        concurrency_limit=1, api_name=False)
        app.load(lambda: (controller.training.current_run_id, gr.Timer(value=2, active=bool(controller.training.current_run_id))),
                 outputs=[run_state, training_timer], api_name=False)
    return app
