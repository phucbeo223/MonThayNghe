"""Đọc ảnh RGB, chuẩn hóa và Dataset cho ViT."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms


# Tao chuoi xu ly anh: doi kich thuoc ve 224 x 224, chuyen thanh tensor va chuan hoa.
def transform_image():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


# Mo anh, chinh huong theo EXIF va chuyen sang RGB.
def open_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class ImageRows(torch.utils.data.Dataset):
    # Luu danh sach duong dan anh va chuan bi phep bien doi dung cho tung anh.
    def __init__(self, frame: pd.DataFrame):
        self.paths = frame.image_path.tolist()
        self.transform = transform_image()

    # Tra ve so anh trong tap du lieu.
    def __len__(self):
        return len(self.paths)

    # Doc anh tai vi tri index va tra ve tensor da tien xu ly.
    def __getitem__(self, index):
        return self.transform(open_rgb(self.paths[index]))
