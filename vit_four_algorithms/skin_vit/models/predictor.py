"""Nạp mô hình đã lưu và dự đoán ảnh mới."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd
import torch
from PIL import Image, ImageOps

from ..config import ALGORITHMS, CLASS_NAMES, DEFAULT_OUTPUT, LABELS
from ..data.images import transform_image
from ..files import sha256_file
from .probabilities import class_probabilities, load_svm_calibration
from .vit import load_extractor

PROBABILITY_COLUMN = "Xác suất ước lượng (%)"
RESULT_COLUMNS = ["Mã lớp", "Loại tổn thương", PROBABILITY_COLUMN]


class Predictor:
    # Kiem tra file mo hinh, nap ViT va bon pipeline da huan luyen de du doan anh moi.
    def __init__(self, output=DEFAULT_OUTPUT, device="auto"):
        torch.set_num_threads(4)
        self.output = Path(output).resolve()
        self.manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        if not self.manifest.get("complete") or self.manifest.get("smoke"):
            raise ValueError("Use a completed full run, not smoke-test artifacts")
        checkpoint = (self.output / self.manifest["checkpoint"]).resolve()
        if sha256_file(checkpoint) != self.manifest["checkpoint_sha256"]:
            raise ValueError("ViT checkpoint differs from the trained artifact")
        self.extractor, self.device = load_extractor(checkpoint, device)
        self.transform = transform_image()
        self.pipelines = {}
        for name in ALGORITHMS:
            path = self.output / "models" / f"{name}.joblib"
            if sha256_file(path) != self.manifest["model_sha256"][name]:
                raise ValueError(f"Classifier artifact changed: {name}")
            self.pipelines[name] = joblib.load(path)
        self.svm_calibration = load_svm_calibration(self.manifest)

    # Tra ve lop co xac suat cao nhat va bang phan tram cua bay lop.
    def predict(self, image: Image.Image, algorithm: str | None = None):
        algorithm = algorithm or self.manifest["best_algorithm"]
        if algorithm not in self.pipelines:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = self.extractor(tensor).float().cpu().numpy()
        pipeline = self.pipelines[algorithm]
        probabilities = class_probabilities(pipeline, features, self.svm_calibration)[0]
        label = LABELS[probabilities.argmax()]
        table = pd.DataFrame(
            {"Mã lớp": LABELS, "Loại tổn thương": [CLASS_NAMES[x] for x in LABELS],
             PROBABILITY_COLUMN: probabilities * 100}
        ).sort_values(PROBABILITY_COLUMN, ascending=False, kind="stable").round(2)
        meaning = "Xác suất ước lượng cao nhất"
        return label, table, meaning, algorithm
