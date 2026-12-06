"""Trạng thái ứng dụng và xử lý yêu cầu dự đoán từ giao diện."""

import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import threading
import time
import gradio as gr
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits

from ..config import CLASS_NAMES, LABELS
from ..evaluation.reports import classification_table
from ..models.predictor import Predictor, PROBABILITY_COLUMN
from ..training.jobs import RetrainingManager, is_complete, read_json
from .tables import comparison_table


# Kiem tra luot huan luyen da hoan tat va co the dung de du doan.
def load_status(output):
    return is_complete(output)


class AppController:
    # Luu thiet bi, thu muc ket qua va chuan bi khoa de xu ly yeu cau du doan.
    def __init__(self, output, device, training_root=None):
        self.output = Path(output).resolve()
        self.initial_output = self.output
        self.device = device
        self.predictor = None
        self.lock = threading.RLock()
        self.ready = load_status(output)
        self.training = RetrainingManager(training_root)

    def available_runs(self):
        paths = [self.initial_output] + self.training.completed_runs()
        return [(f"{path.name} · {read_json(path / 'manifest.json').get('best_algorithm', '')}", str(path))
                for path in dict.fromkeys(paths) if load_status(path)]

    def active_description(self):
        with self.lock:
            if not self.ready:
                return "**Chưa có mô hình đang dùng.** Mở tab **Huấn luyện lại** để tạo mô hình từ bộ ảnh có nhãn."
            manifest = read_json(self.output / "manifest.json")
            return f"Đang dùng phiên bản **{self.output.name}** · Thuật toán tốt nhất theo validation: **{manifest['best_algorithm']}**."

    def activate(self, output):
        if not output or str(Path(output).resolve()) not in {value for _, value in self.available_runs()}:
            raise ValueError("Hãy chọn một phiên bản huấn luyện đã hoàn tất trong danh sách.")
        output = Path(output).resolve()
        with self.lock:
            # Verify all hashes and load the new model before replacing the active version.
            predictor = Predictor(output, self.device)
            self.predictor = predictor
            self.output = output
            self.ready = True

    def result_views(self, algorithm="DT"):
        with self.lock:
            plot = self.output / "comparison.png"
            files = [str(self.output / name) for name in ("comparison.csv", "REPORT.md", "protocol.json", "search_results.csv")
                     if (self.output / name).is_file()]
            return (comparison_table(self.output), str(plot) if plot.is_file() else None,
                    files, self.confusion(algorithm), self.classification(algorithm))

    def classification(self, algorithm):
        with self.lock:
            return classification_table(self.output, algorithm)

    # Nhan anh va lua chon tu giao dien, goi mo hinh roi tra ve thong bao va bang diem.
    def predict(self, image, selection):
        if image is None:
            raise gr.Error("Vui lòng tải ảnh tổn thương da trước khi phân tích.")
        if not self.ready:
            raise gr.Error("Chưa có mô hình. Hãy huấn luyện hoặc chọn một phiên bản đã hoàn tất trước.")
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
                f"{meaning}: **{table.iloc[0][PROBABILITY_COLUMN]:.2f}%**\n\n"
                f"Thuật toán: **{used}** · Thời gian phân tích: **{elapsed:.2f} giây**.\n\n"
            )
            return message, table
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            raise gr.Error(f"Không thể phân tích ảnh: {error}") from error

    # Doc ma tran nham lan cua thuat toan dang duoc chon de hien thi tren giao dien.
    def confusion(self, algorithm):
        with self.lock:
            path = self.output / "evaluation" / algorithm / "confusion_matrix.csv"
            if not path.exists():
                return pd.DataFrame(columns=["Nhãn thật"] + LABELS)
            return pd.read_csv(path).rename(columns={"true_label": "Nhãn thật"})
