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
from .scores import model_scores
from .vit import load_extractor


class Predictor:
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

    def predict(self, image: Image.Image, algorithm: str | None = None):
        algorithm = algorithm or self.manifest["best_algorithm"]
        if algorithm not in self.pipelines:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = self.extractor(tensor).float().cpu().numpy()
        pipeline = self.pipelines[algorithm]
        label = str(pipeline.predict(features)[0])
        scores, meaning = model_scores(pipeline, features)
        table = pd.DataFrame(
            {"Mã lớp": LABELS, "Loại tổn thương": [CLASS_NAMES[x] for x in LABELS], "Điểm": scores[0]}
        ).sort_values("Điểm", ascending=False)
        return label, table, meaning, algorithm
