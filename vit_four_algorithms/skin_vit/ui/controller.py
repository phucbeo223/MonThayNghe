"""Trạng thái ứng dụng và xử lý yêu cầu dự đoán từ giao diện."""

import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import json
import threading
import time
import gradio as gr
import pandas as pd
from threadpoolctl import threadpool_limits

from ..config import CLASS_NAMES, LABELS
from ..models.predictor import Predictor


def load_status(output):
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    ready = bool(manifest.get("complete") and not manifest.get("smoke"))
    winner = manifest.get("best_algorithm", "Chưa huấn luyện")
    status = (
        f"**Đã sẵn sàng.** Mô hình được chọn theo validation Macro-F1: **{winner}**."
        if ready else "**Chưa có kết quả huấn luyện đầy đủ.** Chạy `python -m skin_vit train` trong thư mục dự án, sau đó mở lại giao diện."
    )
    protocol_path = output / "protocol.json"
    if ready and protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        counts = protocol.get("class_counts", {}).get("train", {})
        if counts:
            is_balanced = max(counts.values()) - min(counts.values()) <= 1
            distribution = "cân bằng" if is_balanced else "gốc, chưa cân bằng"
            status += f"\n\n**Dữ liệu train:** {distribution}, {sum(counts.values()):,} mẫu; từ {min(counts.values()):,} đến {max(counts.values()):,} mẫu/lớp."
    return ready, status


class AppController:
    def __init__(self, output, device):
        self.output = output
        self.device = device
        self.predictor = None
        self.lock = threading.Lock()
        self.ready, self.status = load_status(output)

    def predict(self, image, selection):
        if image is None:
            raise gr.Error("Vui lòng tải ảnh tổn thương da trước khi phân tích.")
        if not self.ready:
            raise gr.Error("Chưa có mô hình. Hãy chạy python -m skin_vit train trước.")
        try:
            with self.lock, threadpool_limits(limits=4):
                if self.predictor is None:
                    self.predictor = Predictor(self.output, self.device)
                started = time.perf_counter()
                algorithm = None if selection == "Tự động — mô hình tốt nhất" else selection
                label, table, meaning, used = self.predictor.predict(image, algorithm)
                elapsed = time.perf_counter() - started
            message = (
                f"### {CLASS_NAMES[label]} (`{label}`)\n\n"
                f"Thuật toán: **{used}** · Thời gian xử lý ViT + phân loại: **{elapsed:.2f} giây**.\n\n"
                f"{meaning}. Điểm số không phải mức chắc chắn chẩn đoán."
            )
            return message, table
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            raise gr.Error(f"Không thể phân tích ảnh: {error}") from error

    def confusion(self, algorithm):
        path = self.output / "evaluation" / algorithm / "confusion_matrix.csv"
        if not path.exists():
            return pd.DataFrame(columns=["Nhãn thật"] + LABELS)
        return pd.read_csv(path).rename(columns={"true_label": "Nhãn thật"})
