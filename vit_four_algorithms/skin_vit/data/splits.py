"""Đọc CSV và kiểm tra rò rỉ giữa train, validation, test."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from ..config import LABELS


# Doc ba tap train, validation, test tu CSV va kiem tra nhan, duong dan va su trung lap.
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


# So sanh tung cap tap de phat hien anh, anh nguon hoac ton thuong xuat hien o ca hai tap.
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
            if "patient_id" in frames[left] and "patient_id" in frames[right]:
                left_patients = set(frames[left].patient_id.dropna()) - {""}
                right_patients = set(frames[right].patient_id.dropna()) - {""}
                if left_patients & right_patients:
                    raise ValueError(f"Leakage: patient_id overlaps between {left} and {right}")
