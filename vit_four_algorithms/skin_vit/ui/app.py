"""Bố cục các tab và thành phần giao diện Gradio."""

import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from pathlib import Path
import gradio as gr
import pandas as pd

from ..config import ALGORITHMS, CLASS_NAMES, DEFAULT_OUTPUT, LABELS
from ..evaluation.reports import classification_table
from .controller import AppController
from .style import CSS
from .tables import comparison_table


def create_app(output=DEFAULT_OUTPUT, device="auto"):
    output = Path(output).resolve()
    controller = AppController(output, device)
    with gr.Blocks(
        title="ViT · So sánh 4 thuật toán", css=CSS,
        theme=gr.themes.Soft(primary_hue="teal", secondary_hue="blue", font=["Segoe UI", "Arial", "sans-serif"]),
        analytics_enabled=False,
    ) as app:
        gr.Markdown(
            "# ViT · Phân loại tổn thương da\n"
            "Một bộ đặc trưng ảnh, bốn thuật toán: **DT · kNN · SVM · ANN**.", elem_id="hero",
        )
        gr.Markdown(controller.status)
        with gr.Tab("Phân tích ảnh"):
            with gr.Row():
                with gr.Column(scale=1):
                    image = gr.Image(type="pil", sources=["upload"], label="Ảnh tổn thương da", height=310)
                    choice = gr.Dropdown(
                        ["Tự động — mô hình tốt nhất"] + ALGORITHMS,
                        value="Tự động — mô hình tốt nhất", label="Thuật toán phân loại",
                    )
                    submit = gr.Button("Phân tích ảnh", variant="primary", interactive=controller.ready)
                    clear = gr.ClearButton([image], value="Xóa ảnh")
                with gr.Column(scale=1):
                    result = gr.Markdown("Tải ảnh và bấm **Phân tích ảnh** để xem kết quả.")
                    scores = gr.Dataframe(
                        headers=["Mã lớp", "Loại tổn thương", "Điểm"],
                        label="Điểm của từng lớp", interactive=False,
                    )
            submit.click(controller.predict, [image, choice], [result, scores], concurrency_limit=1, api_name="predict")
            clear.click(lambda: ("Tải ảnh và bấm **Phân tích ảnh** để xem kết quả.", pd.DataFrame(columns=["Mã lớp", "Loại tổn thương", "Điểm"])), outputs=[result, scores], api_name=False)
        with gr.Tab("So sánh thuật toán"):
            gr.Markdown("Mô hình được chọn bằng **Macro-F1 trên validation**. Điểm test chỉ dùng báo cáo sau khi đã chọn. Thời gian trong bảng chỉ tính bộ phân loại, chưa gồm ViT.")
            gr.Markdown("**Precision, Recall và F1 macro** là trung bình đều giữa bảy lớp. **Weighted-F1** tính theo số ảnh mỗi lớp. Balanced Accuracy bằng Recall macro trong bài toán đa lớp này. Có thể cuộn ngang để xem đủ chỉ số.")
            gr.Dataframe(value=comparison_table(output), interactive=False, label="Kết quả thực nghiệm")
            if (output / "comparison.png").exists():
                gr.Image(value=str(output / "comparison.png"), label="Macro-F1 validation và test", interactive=False)
            files = [str(output / name) for name in ("comparison.csv", "REPORT.md", "protocol.json", "search_results.csv") if (output / name).exists()]
            if files:
                gr.File(value=files, label="Tải báo cáo", interactive=False)
            cm_choice = gr.Dropdown(ALGORITHMS, value="DT", label="Xem chi tiết thuật toán")
            matrix = gr.Dataframe(value=controller.confusion("DT"), interactive=False, label="Hàng: nhãn thật · Cột: dự đoán · Đơn vị: số ảnh")
            per_class = gr.Dataframe(value=classification_table(output, "DT"), interactive=False, label="Precision / Recall / F1 theo từng lớp và trung bình")
            cm_choice.change(controller.confusion, cm_choice, matrix, api_name="confusion_matrix")
            cm_choice.change(lambda algorithm: classification_table(output, algorithm), cm_choice, per_class, api_name="classification_report")
        with gr.Tab("Thông tin dự án"):
            gr.Markdown(
                "### Quy trình\nẢnh RGB → ViT-B/16 cố định → 768 đặc trưng → DT / kNN / SVM / ANN–MLP.\n\n"
                "Bốn bộ phân loại dùng cùng train/validation/test. Bộ chuẩn hóa chỉ học từ train. "
                "Không cập nhật trọng số ViT trong thí nghiệm này.\n\n"
                "ViT được kế thừa từ thí nghiệm trước trên HAM10000; đây là so sánh các bộ phân loại "
                "trên đặc trưng đã học, dùng bộ kiểm thử nội bộ cũ.\n\n"
                "### Bảy lớp tổn thương\n" + "\n".join(f"- **{code}**: {CLASS_NAMES[code]}" for code in LABELS)
            )
        gr.Markdown(
            "Ứng dụng phục vụ học tập và nghiên cứu, hỗ trợ phân loại ảnh; kết quả không thay thế chẩn đoán của bác sĩ.",
            elem_classes="footer-note",
        )
    return app
