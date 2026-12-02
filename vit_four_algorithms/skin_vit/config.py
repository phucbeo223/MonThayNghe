"""Nhãn lớp, kiến trúc ViT và các đường dẫn mặc định."""

from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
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
