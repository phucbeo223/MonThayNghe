"""Shared frozen ViT, split validation, classifiers and local inference."""

from __future__ import annotations

import hashlib
import json
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torchvision import transforms

PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parent
LABELS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES = {
    "akiec": "Dày sừng quang hóa / ung thư biểu mô trong biểu bì",
    "bcc": "Ung thư biểu mô tế bào đáy",
    "bkl": "Tổn thương dạng dày sừng lành tính",
    "df": "U xơ da",
    "mel": "U hắc tố ác tính",
    "nv": "Nốt ruồi tế bào hắc tố",
    "vasc": "Tổn thương mạch máu",
}
ALGORITHMS = ["DT", "kNN", "SVM", "ANN"]
ARCHITECTURE = "vit_base_patch16_224"
FEATURE_VERSION = "vit-cls-fp32-rgb-resize224-imagenet-v1"
DEFAULT_CHECKPOINT = (
    WORKSPACE / "results/benchmark_70train_30frozen/vit_base_patch16_224/best_model.pth"
)
if not DEFAULT_CHECKPOINT.is_file():
    DEFAULT_CHECKPOINT = PROJECT / "assets/vit_b16_0cc2ed39f976246b.pth"
DEFAULT_SPLITS = WORKSPACE / "results/ham10000/data"
DEFAULT_OUTPUT = PROJECT / "artifacts/full"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def load_splits(directory: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for split in ("train", "validation", "test"):
        csv = Path(directory) / f"{split}.csv"
        frame = pd.read_csv(csv, keep_default_na=False)
        required = {"image_id", "lesion_id", "dx", "image_path"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{csv}: missing columns {required - set(frame.columns)}")
        if frame.empty or frame[list(required)].eq("").any().any():
            raise ValueError(f"{csv}: empty split or missing identifiers/labels/paths")
        if frame.image_id.duplicated().any():
            raise ValueError(f"{csv}: duplicate sample image_id; copied images need unique sample IDs")
        if "source_image_id" in frame:
            if frame.source_image_id.eq("").any():
                raise ValueError(f"{csv}: missing source_image_id")
            if split != "train" and frame.source_image_id.duplicated().any():
                raise ValueError(f"{csv}: resampling is allowed only in train")
            groups = frame.groupby("source_image_id")[["dx", "lesion_id"]].nunique()
            if (groups > 1).any().any():
                raise ValueError(f"{csv}: copies of an image have conflicting labels or lesions")
        if set(frame.dx) != set(LABELS):
            raise ValueError(f"{csv}: expected all seven labels {LABELS}")
        paths = []
        for raw in frame.image_path:
            path = Path(raw)
            if not path.is_absolute():
                path = (directory / path).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Missing image: {path}")
            paths.append(str(path))
        frame = frame.copy()
        frame["image_path"] = paths
        frames[split] = frame
    validate_disjoint(frames)
    return frames


def validate_disjoint(frames: dict[str, pd.DataFrame]) -> None:
    names = list(frames)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            for column in ("image_id", "lesion_id", "image_path"):
                if set(frames[left][column]) & set(frames[right][column]):
                    raise ValueError(f"Leakage: {column} overlaps between {left} and {right}")
            left_source = frames[left].get("source_image_id", frames[left].image_id)
            right_source = frames[right].get("source_image_id", frames[right].image_id)
            if set(left_source) & set(right_source):
                raise ValueError(f"Leakage: source_image_id overlaps between {left} and {right}")
            if "sha256" in frames[left] and "sha256" in frames[right]:
                if set(frames[left].sha256) & set(frames[right].sha256):
                    raise ValueError(f"Leakage: identical image hashes between {left} and {right}")


def transform_image():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def open_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu.")
    return device


def load_extractor(checkpoint: Path, device: str = "auto"):
    import timm

    device = resolve_device(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=len(LABELS))
    model.load_state_dict(state, strict=True)
    model.reset_classifier(0)  # CLS representation before the old seven-class head.
    model.requires_grad_(False)
    model.eval()
    return model.to(device), device


class ImageRows(torch.utils.data.Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.paths = frame.image_path.tolist()
        self.transform = transform_image()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return self.transform(open_rgb(self.paths[index]))


def feature_fingerprint(frame: pd.DataFrame, checkpoint_hash: str) -> str:
    digest = hashlib.sha256((FEATURE_VERSION + checkpoint_hash).encode())
    for row in frame.itertuples():
        stat = Path(row.image_path).stat()
        digest.update(
            f"{row.image_id}|{row.lesion_id}|{row.dx}|{row.image_path}|"
            f"{stat.st_size}|{stat.st_mtime_ns}\n".encode()
        )
    return digest.hexdigest()


def extract_features(model, device, frame, destination, batch_size=16, workers=0):
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as saved:
            features = saved["features"]
            if not np.array_equal(saved["image_ids"], frame.image_id.to_numpy(dtype=str)):
                raise ValueError("Feature cache row order mismatch")
        if features.shape != (len(frame), 768) or not np.isfinite(features).all():
            raise ValueError("Invalid feature cache")
        print(f"  Cache: {len(features)} images", flush=True)
        return features
    loader = torch.utils.data.DataLoader(
        ImageRows(frame), batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=device == "cuda",
    )
    batches = []
    with torch.inference_mode():
        for index, images in enumerate(loader):
            features = model(images.to(device, non_blocking=True)).float().cpu().numpy()
            batches.append(features)
            if (index + 1) % 25 == 0 or index + 1 == len(loader):
                print(f"  Extracted {min((index + 1) * batch_size, len(frame))}/{len(frame)}", flush=True)
    features = np.concatenate(batches)
    if features.shape != (len(frame), 768) or not np.isfinite(features).all():
        raise ValueError("Invalid ViT features")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary, features=features, image_ids=frame.image_id.to_numpy(dtype=str)
    )
    temporary.replace(destination)
    return features


def candidates(algorithm: str, seed=42, smoke=False):
    if algorithm == "DT":
        configs = [
            {"max_depth": 8, "min_samples_leaf": 3},
            {"max_depth": 16, "min_samples_leaf": 3},
            {"max_depth": None, "min_samples_leaf": 5},
        ]
        factory = partial(DecisionTreeClassifier, random_state=seed)
    elif algorithm == "kNN":
        configs = [{"n_neighbors": k, "weights": "distance"} for k in (3, 7, 15)]
        factory = partial(KNeighborsClassifier, n_jobs=1)
    elif algorithm == "SVM":
        configs = [{"C": c, "gamma": "scale"} for c in (0.1, 1.0, 10.0)]
        factory = partial(SVC, kernel="rbf", probability=False, cache_size=512)
    elif algorithm == "ANN":
        configs = [
            {"hidden_layer_sizes": (128,), "alpha": 0.0001},
            {"hidden_layer_sizes": (128,), "alpha": 0.01},
            {"hidden_layer_sizes": (128, 64), "alpha": 0.001},
        ]
        factory = partial(MLPClassifier,
            random_state=seed, max_iter=5 if smoke else 200,
            early_stopping=False, n_iter_no_change=15, batch_size="auto",
            learning_rate_init=0.001,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    for config in configs[:1] if smoke else configs:
        yield config, Pipeline([("scale", StandardScaler()), ("classifier", factory(**config))])


def metrics(y_true, prediction):
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision_macro": float(precision_score(y_true, prediction, labels=LABELS, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, prediction, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, prediction, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, prediction, labels=LABELS, average="weighted", zero_division=0)),
    }


def model_scores(pipeline, features):
    """Return scores with an explicit meaning; SVM margins are NOT probabilities."""
    classes = list(pipeline.classes_)
    if hasattr(pipeline, "predict_proba"):
        scores = pipeline.predict_proba(features)
        meaning = "Xác suất đầu ra của mô hình (chưa hiệu chỉnh)"
    else:
        scores = pipeline.decision_function(features)
        meaning = "Điểm quyết định SVM (không phải xác suất)"
    order = [classes.index(label) for label in LABELS]
    return scores[:, order], meaning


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
