"""Local Vietnamese Gradio interface for the four ViT classifiers."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path

# Keep the local application usable without analytics/network requests.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import pandas as pd
from threadpoolctl import threadpool_limits

from core import ALGORITHMS, CLASS_NAMES, DEFAULT_OUTPUT, LABELS, Predictor
from reporting import classification_table

CSS = """
.gradio-container {max-width: 1160px !important; font-family: 'Segoe UI', sans-serif;}
#hero {background: linear-gradient(110deg, #123458, #0f766e); color: white;
       border-radius: 18px; padding: 24px 28px; margin-bottom: 16px;}
#hero h1, #hero p {color: white !important;}
.footer-note {color: #475569; font-size: 0.95rem;}
"""


def comparison_table(output):
    path = output / "comparison.csv"
    if not path.exists():
        return pd.DataFrame(columns=[
            "Thuật toán", "Được chọn", "Validation Macro-F1 (%)", "Test Accuracy (%)",
            "Test Precision macro (%)", "Test Recall macro (%)", "Test Macro-F1 (%)",
            "Test Weighted-F1 (%)", "Test Balanced Accuracy (%)", "Bộ phân loại (ms/ảnh)",
        ])
    raw = pd.read_csv(path)
    return pd.DataFrame({
        "Thuật toán": raw.algorithm,
        "Được chọn": raw.selected.map({True: "✓", False: ""}),
        "Validation Macro-F1 (%)": (raw.validation_macro_f1 * 100).round(2),
        "Test Accuracy (%)": (raw.test_accuracy * 100).round(2),
        "Test Precision macro (%)": (raw.test_precision_macro * 100).round(2),
        "Test Recall macro (%)": (raw.test_recall_macro * 100).round(2),
        "Test Macro-F1 (%)": (raw.test_macro_f1 * 100).round(2),
        "Test Weighted-F1 (%)": (raw.test_weighted_f1 * 100).round(2),
        "Test Balanced Accuracy (%)": (raw.test_balanced_accuracy * 100).round(2),
        "Bộ phân loại (ms/ảnh)": raw.classifier_ms_per_image.round(3),
    })


def create_app(output=DEFAULT_OUTPUT, device="auto"):
    output = Path(output).resolve()
    predictor = None
    lock = threading.Lock()
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    ready = bool(manifest.get("complete") and not manifest.get("smoke"))
    winner = manifest.get("best_algorithm", "Chưa huấn luyện")
    status = (
        f"**Đã sẵn sàng.** Mô hình được chọn theo validation Macro-F1: **{winner}**."
        if ready else "**Chưa có kết quả huấn luyện đầy đủ.** Chạy `train.ps1` trong thư mục dự án, sau đó mở lại giao diện."
    )
    protocol_path = output / "protocol.json"
    if ready and protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        counts = protocol.get("class_counts", {}).get("train", {})
        if counts:
            is_balanced = max(counts.values()) - min(counts.values()) <= 1
            distribution = "cân bằng" if is_balanced else "gốc, chưa cân bằng"
            status += f"\n\n**Dữ liệu train:** {distribution}, {sum(counts.values()):,} mẫu; từ {min(counts.values()):,} đến {max(counts.values()):,} mẫu/lớp."

    def predict(image, selection):
        nonlocal predictor
        if image is None:
            raise gr.Error("Vui lòng tải ảnh tổn thương da trước khi phân tích.")
        if not ready:
            raise gr.Error("Chưa có mô hình. Hãy chạy train.ps1 trước.")
        try:
            with lock, threadpool_limits(limits=4):
                if predictor is None:
                    predictor = Predictor(output, device)
                started = time.perf_counter()
                algorithm = None if selection == "Tự động — mô hình tốt nhất" else selection
                label, table, meaning, used = predictor.predict(image, algorithm)
                elapsed = time.perf_counter() - started
            message = (
                f"### {CLASS_NAMES[label]} (`{label}`)\n\n"
                f"Thuật toán: **{used}** · Thời gian xử lý ViT + phân loại: **{elapsed:.2f} giây**.\n\n"
                f"{meaning}. Điểm số không phải mức chắc chắn chẩn đoán."
            )
            return message, table
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            raise gr.Error(f"Không thể phân tích ảnh: {error}") from error

    def confusion(algorithm):
        path = output / "evaluation" / algorithm / "confusion_matrix.csv"
        if not path.exists():
            return pd.DataFrame(columns=["Nhãn thật"] + LABELS)
        return pd.read_csv(path).rename(columns={"true_label": "Nhãn thật"})

    with gr.Blocks(
        title="ViT · So sánh 4 thuật toán", css=CSS,
        theme=gr.themes.Soft(primary_hue="teal", secondary_hue="blue", font=["Segoe UI", "Arial", "sans-serif"]),
        analytics_enabled=False,
    ) as app:
        gr.Markdown(
            "# ViT · Phân loại tổn thương da\n"
            "Một bộ đặc trưng ảnh, bốn thuật toán: **DT · kNN · SVM · ANN**.", elem_id="hero",
        )
        gr.Markdown(status)
        with gr.Tab("Phân tích ảnh"):
            with gr.Row():
                with gr.Column(scale=1):
                    image = gr.Image(type="pil", sources=["upload"], label="Ảnh tổn thương da", height=310)
                    choice = gr.Dropdown(
                        ["Tự động — mô hình tốt nhất"] + ALGORITHMS,
                        value="Tự động — mô hình tốt nhất", label="Thuật toán phân loại",
                    )
                    submit = gr.Button("Phân tích ảnh", variant="primary", interactive=ready)
                    clear = gr.ClearButton([image], value="Xóa ảnh")
                with gr.Column(scale=1):
                    result = gr.Markdown("Tải ảnh và bấm **Phân tích ảnh** để xem kết quả.")
                    scores = gr.Dataframe(
                        headers=["Mã lớp", "Loại tổn thương", "Điểm"],
                        label="Điểm của từng lớp", interactive=False,
                    )
            submit.click(predict, [image, choice], [result, scores], concurrency_limit=1, api_name="predict")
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
            matrix = gr.Dataframe(value=confusion("DT"), interactive=False, label="Hàng: nhãn thật · Cột: dự đoán · Đơn vị: số ảnh")
            per_class = gr.Dataframe(value=classification_table(output, "DT"), interactive=False, label="Precision / Recall / F1 theo từng lớp và trung bình")
            cm_choice.change(confusion, cm_choice, matrix, api_name="confusion_matrix")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    create_app(args.output, args.device).queue().launch(
        server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=False,
    )
