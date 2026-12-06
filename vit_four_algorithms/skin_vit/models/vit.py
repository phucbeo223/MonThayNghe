"""Nạp checkpoint, bỏ đầu phân loại và đóng băng ViT."""

from pathlib import Path
import torch

from ..config import ARCHITECTURE, LABELS


# Chon CPU hoac CUDA theo yeu cau va kha nang cua may.
def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu.")
    return device


# Nap checkpoint ViT, bo dau phan loai va dong bang trong so de trich dac trung.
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
