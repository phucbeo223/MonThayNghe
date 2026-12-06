"""Nhận bộ ảnh có nhãn và tạo bộ chia riêng cho một lượt huấn luyện."""

from __future__ import annotations

import csv
import io
import stat
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from ..config import LABELS
from ..files import sha256_file, write_json
from .splits import load_splits, validate_disjoint

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_IMAGES = 30_000
MAX_TOTAL_BYTES = 2 * 1024 ** 3
MAX_IMAGE_BYTES = 40 * 1024 ** 2
MAX_METADATA_BYTES = 10 * 1024 ** 2


def _safe_name(name):
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or any(":" in part for part in path.parts):
        raise ValueError("ZIP/CSV chứa đường dẫn không hợp lệ. Chỉ dùng đường dẫn tương đối trong bộ ảnh.")
    return path.as_posix()


def _read_metadata(content):
    if len(content) > MAX_METADATA_BYTES:
        raise ValueError("CSV nhãn vượt quá giới hạn 10 MB.")
    try:
        rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Không đọc được CSV nhãn. Hãy lưu CSV theo mã hóa UTF-8.") from error
    if not rows or not {"image_path", "dx", "lesion_id"}.issubset(rows[0]):
        raise ValueError("CSV cần các cột image_path, dx, lesion_id; patient_id và image_id là tùy chọn.")
    result = {}
    for raw in rows:
        row = {key: (value or "").strip() for key, value in raw.items() if key is not None and isinstance(value, (str, type(None)))}
        if any(not row.get(key) for key in ("image_path", "dx", "lesion_id")):
            raise ValueError("CSV có dòng thiếu tên ảnh, nhãn hoặc lesion_id.")
        name = _safe_name(row["image_path"])
        if name.casefold() in result:
            raise ValueError(f"CSV lặp tên ảnh: {name}.")
        if row["dx"] not in LABELS:
            raise ValueError(f"Nhãn không hợp lệ cho {name}: {row['dx']}.")
        if "patient_id" in row and not row["patient_id"]:
            raise ValueError("Nếu có cột patient_id thì mọi dòng phải có mã bệnh nhân.")
        result[name.casefold()] = row
    return result


def _collect_inputs(files, metadata_path, images_dir, cancel_check=None):
    paths = [Path(path) for path in files]
    if not paths:
        raise ValueError("Vui lòng tải một ZIP bộ ảnh hoặc nhiều ảnh kèm CSV nhãn.")
    archives = [path for path in paths if path.suffix.lower() == ".zip"]
    if archives and (len(paths) != 1):
        raise ValueError("Mỗi lần chỉ nhận một ZIP; không trộn ZIP với ảnh rời.")
    metadata_content = None
    if metadata_path:
        path = Path(metadata_path)
        if path.stat().st_size > MAX_METADATA_BYTES:
            raise ValueError("CSV nhãn vượt quá giới hạn 10 MB.")
        metadata_content = path.read_bytes()
    records = []
    total = 0
    seen_names = set()

    def save_image(name, stream, size):
        nonlocal total
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Đã dừng chuẩn bị dữ liệu.")
        name = _safe_name(name)
        if name.casefold() in seen_names:
            raise ValueError(f"Bộ ảnh lặp tên tệp: {name}.")
        seen_names.add(name.casefold())
        if len(records) >= MAX_IMAGES or size > MAX_IMAGE_BYTES or total + size > MAX_TOTAL_BYTES:
            raise ValueError("Bộ ảnh vượt giới hạn: 30.000 ảnh, 40 MB/ảnh, tổng 2 GB sau giải nén.")
        target = images_dir / f"{len(records):06d}{PurePosixPath(name).suffix.lower()}"
        written = 0
        with target.open("wb") as handle:
            while chunk := stream.read(1024 * 1024):
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("Đã dừng chuẩn bị dữ liệu.")
                written += len(chunk)
                if written > MAX_IMAGE_BYTES or total + written > MAX_TOTAL_BYTES:
                    raise ValueError("Dung lượng ảnh sau giải nén vượt giới hạn.")
                handle.write(chunk)
        total += written
        try:
            with Image.open(target) as image:
                if image.width * image.height > 25_000_000:
                    raise ValueError("Ảnh vượt giới hạn 25 triệu điểm ảnh.")
                image.verify()
            with Image.open(target) as image:
                image.convert("RGB").load()
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError(f"Ảnh hỏng hoặc không đọc được: {name}.") from error
        records.append({"original_path": name, "image_path": str(target.resolve()), "sha256": sha256_file(target)})

    if archives:
        try:
            with zipfile.ZipFile(archives[0]) as archive:
                entries = archive.infolist()
                if len(entries) > MAX_IMAGES * 2 + 100:
                    raise ValueError("ZIP có quá nhiều tệp hoặc thư mục.")
                if sum(entry.file_size for entry in entries) > MAX_TOTAL_BYTES:
                    raise ValueError("ZIP vượt giới hạn tổng 2 GB sau giải nén.")
                embedded = []
                for entry in entries:
                    name = _safe_name(entry.filename)
                    if stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
                        raise ValueError("ZIP không được chứa liên kết tệp hoặc tệp có mật khẩu.")
                    parts = PurePosixPath(name).parts
                    if entry.is_dir() or any(part.startswith(".") or part == "__MACOSX" for part in parts):
                        continue
                    suffix = PurePosixPath(name).suffix.lower()
                    if suffix in IMAGE_EXTENSIONS:
                        with archive.open(entry) as stream:
                            save_image(name, stream, entry.file_size)
                    elif PurePosixPath(name).name.lower() in {"metadata.csv", "labels.csv"}:
                        if entry.file_size > MAX_METADATA_BYTES:
                            raise ValueError("CSV nhãn vượt quá giới hạn 10 MB.")
                        embedded.append(archive.read(entry))
                if metadata_content is None:
                    if len(embedded) > 1:
                        raise ValueError("ZIP có nhiều CSV nhãn. Hãy chỉ giữ một metadata.csv hoặc labels.csv.")
                    metadata_content = embedded[0] if embedded else None
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as error:
            raise ValueError("Không đọc được ZIP. Hãy tạo lại ZIP không có mật khẩu.") from error
    else:
        if metadata_content is None:
            raise ValueError("Ảnh rời cần CSV nhãn với các cột image_path, dx, lesion_id.")
        for path in paths:
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"Định dạng ảnh không hỗ trợ: {path.name}.")
            with path.open("rb") as stream:
                save_image(path.name, stream, path.stat().st_size)
    if not records:
        raise ValueError("Không tìm thấy ảnh JPG, PNG, WEBP, BMP hoặc TIFF trong bộ dữ liệu.")
    return records, _read_metadata(metadata_content) if metadata_content is not None else None


def _label_and_group(records, metadata):
    parents = {}

    def find(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def union(left, right):
        parents[find(left)] = find(right)

    basenames = {}
    if metadata is not None:
        for key in metadata:
            basenames.setdefault(PurePosixPath(key).name, []).append(key)
    used_metadata = set()
    used_basenames = {}
    for record in records:
        name = record["original_path"]
        folder_labels = {part for part in PurePosixPath(name).parts[:-1] if part in LABELS}
        if len(folder_labels) > 1:
            raise ValueError(f"Đường dẫn chứa nhiều nhãn lớp: {name}.")
        folder_label = next(iter(folder_labels), None)
        if metadata is not None:
            key = name.casefold()
            if key not in metadata:
                matches = basenames.get(PurePosixPath(key).name, [])
                if len(matches) != 1:
                    raise ValueError(f"CSV không xác định được nhãn cho ảnh: {name}. Hãy dùng đường dẫn tương đối đầy đủ.")
                key = matches[0]
            if key in used_metadata:
                raise ValueError(f"Nhiều ảnh cùng tên khớp một dòng CSV: {name}. Hãy dùng đường dẫn đầy đủ.")
            used_metadata.add(key)
            row = metadata[key]
            if folder_label and folder_label != row["dx"]:
                raise ValueError(f"Nhãn thư mục và CSV không khớp: {name}.")
            record.update({key: row[key] for key in ("dx", "lesion_id", "patient_id") if key in row})
            record["source_image_id"] = row.get("image_id") or f"upload_{record['sha256']}"
        else:
            if folder_label is None:
                raise ValueError(f"Ảnh {name} chưa có nhãn. Đặt trong thư mục tên lớp hoặc kèm metadata.csv.")
            record.update(dx=folder_label, lesion_id=f"image_{record['sha256']}", source_image_id=f"upload_{record['sha256']}")
        record["image_id"] = f"upload_{record['sha256']}"
        anchor = f"hash:{record['sha256']}"
        for column in ("lesion_id", "patient_id", "source_image_id"):
            if record.get(column):
                union(anchor, f"{column}:{record[column]}")
        used_basenames.setdefault(record["sha256"], set()).add(record["dx"])
    if metadata is not None and used_metadata != set(metadata):
        raise ValueError("CSV có dòng không khớp ảnh được tải lên. Chỉ giữ các dòng của bộ ảnh này.")
    if any(len(labels) > 1 for labels in used_basenames.values()):
        raise ValueError("Có ảnh giống hệt nhau nhưng mang các nhãn khác nhau.")
    frame = pd.DataFrame(records)
    if (frame.groupby("lesion_id").dx.nunique() > 1).any():
        raise ValueError("Các ảnh cùng lesion_id phải có cùng nhãn.")
    frame["_group"] = [find(f"hash:{digest}") for digest in frame.sha256]
    duplicates = int(frame.sha256.duplicated().sum())
    return frame.drop_duplicates("sha256").reset_index(drop=True), duplicates


def _split_new_dataset(frame, seed):
    counts = frame.groupby("dx")._group.nunique().reindex(LABELS, fill_value=0)
    insufficient = counts[counts < 5]
    if not insufficient.empty:
        detail = ", ".join(f"{label}: {count}" for label, count in insufficient.items())
        raise ValueError(f"Bộ dữ liệu mới cần ít nhất 5 nhóm ảnh độc lập mỗi lớp để chia train/validation/test. Hiện có {detail}. Có thể chọn bổ sung vào train hiện tại.")
    # Lesion-only groups have one class: allocate them explicitly so even a
    # small valid dataset retains every class in all three splits.
    if (frame.groupby("_group").dx.nunique() == 1).all():
        rng = np.random.default_rng(seed)
        assigned = {name: [] for name in ("train", "validation", "test")}
        for label in LABELS:
            groups = np.asarray(sorted(frame.loc[frame.dx == label, "_group"].unique()))
            rng.shuffle(groups)
            held_out = max(1, round(len(groups) * .2))
            assigned["validation"].extend(groups[:held_out])
            assigned["test"].extend(groups[held_out:2 * held_out])
            assigned["train"].extend(groups[2 * held_out:])
        return {name: frame.loc[frame._group.isin(groups)].copy() for name, groups in assigned.items()}
    # A patient may contain lesions from several classes; keep that patient
    # intact and check the resulting folds rather than splitting its images.
    for attempt in range(30):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + attempt)
        folds = [indices for _, indices in splitter.split(np.zeros(len(frame)), frame.dx, frame._group)]
        frames = {
            "train": frame.iloc[np.concatenate(folds[2:])].copy(),
            "validation": frame.iloc[folds[0]].copy(),
            "test": frame.iloc[folds[1]].copy(),
        }
        if all(set(part.dx) == set(LABELS) for part in frames.values()) and len(frames["train"]) >= 15:
            return frames
    raise ValueError("Chưa chia được các nhóm để cả ba tập có đủ bảy lớp. Hãy bổ sung các tổn thương/bệnh nhân độc lập cho từng lớp.")


def _append_to_existing(frame, base_splits, cancel_check=None):
    frames = load_splits(Path(base_splits))
    for part in frames.values():
        hashes = []
        for path in part.image_path:
            if cancel_check is not None and cancel_check():
                raise InterruptedError("Đã dừng kiểm tra dữ liệu gốc.")
            hashes.append(sha256_file(Path(path)))
        part["sha256"] = hashes
        if "source_image_id" not in part:
            part["source_image_id"] = part.image_id
    for split in ("validation", "test"):
        for column in ("sha256", "lesion_id", "source_image_id", "patient_id"):
            if column in frame and column in frames[split]:
                if set(frame[column].dropna()) & set(frames[split][column].dropna()):
                    raise ValueError(f"Ảnh mới trùng {column} với tập {split} đang giữ lại. Hãy loại ảnh cùng nguồn/tổn thương khỏi bộ tải lên.")
    old_labels = frames["train"].groupby("sha256").dx.first()
    shared = frame.sha256.isin(old_labels.index)
    if (frame.loc[shared, "dx"].to_numpy() != frame.loc[shared, "sha256"].map(old_labels).to_numpy()).any():
        raise ValueError("Ảnh đã có trong train cũ nhưng nhãn tải lên khác nhãn cũ.")
    skipped = int(shared.sum())
    frame = frame.loc[~shared].copy()
    if frame.empty:
        raise ValueError("Toàn bộ ảnh tải lên đã có trong train hiện tại; chưa có ảnh mới để bổ sung.")
    frames["train"] = pd.concat([frames["train"], frame], ignore_index=True)
    return frames, skipped


def prepare_uploaded_dataset(files, metadata_path, destination, seed=42, base_splits=None, cancel_check=None):
    """Kiểm tra ảnh, chống trùng nhóm và ghi CSV cho pipeline hiện có."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    images_dir = destination / "images"
    images_dir.mkdir()
    records, metadata = _collect_inputs(files, metadata_path, images_dir, cancel_check)
    frame, duplicates = _label_and_group(records, metadata)
    if base_splits is None:
        frames = _split_new_dataset(frame, seed)
        skipped = 0
    else:
        frames, skipped = _append_to_existing(frame, base_splits, cancel_check)
    for name, part in frames.items():
        part = part.drop(columns=["_group"], errors="ignore").fillna("").reset_index(drop=True)
        frames[name] = part
    validate_disjoint(frames)
    splits = destination / "splits"
    splits.mkdir()
    for name, part in frames.items():
        part.to_csv(splits / f"{name}.csv", index=False)
    # Check exactly the same contract as the command-line training pipeline.
    load_splits(splits)
    summary = {
        "mode": "append" if base_splits is not None else "new",
        "uploaded_images": len(records), "unique_images": len(frame),
        "duplicate_uploads_removed": duplicates, "existing_train_duplicates_removed": skipped,
        "metadata_supplied": metadata is not None,
        "grouping": "patient_id + lesion_id + source_image_id + SHA-256" if "patient_id" in frame else "lesion_id + source_image_id + SHA-256" if metadata is not None else "SHA-256 only; lesion/patient identity is unknown",
        "split_counts": {name: len(part) for name, part in frames.items()},
        "class_counts": {name: part.dx.value_counts().reindex(LABELS, fill_value=0).to_dict() for name, part in frames.items()},
        "seed": seed, "base_splits": str(Path(base_splits).resolve()) if base_splits is not None else None,
    }
    write_json(destination / "dataset.json", summary)
    return splits, summary
