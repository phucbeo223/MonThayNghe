"""Chạy một lượt huấn luyện nền, lưu lịch sử và đọc trạng thái cho giao diện."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..config import DEFAULT_CHECKPOINT, PROJECT
from ..data.uploads import prepare_uploaded_dataset
from ..files import sha256_file, write_json


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def is_complete(output):
    manifest = read_json(Path(output) / "manifest.json")
    return bool(manifest.get("complete") and not manifest.get("smoke"))


class RetrainingManager:
    def __init__(self, root=None):
        self.root = Path(root or PROJECT / "artifacts/retrain").resolve()
        self.lock = threading.Lock()
        self.current_run_id = ""
        self.thread = None
        self.process = None
        self.cancel_requested = threading.Event()

    def output_for(self, run_id):
        # IDs are generated here, never interpreted as arbitrary browser-supplied paths.
        if not run_id or Path(run_id).name != run_id or any(char not in "0123456789abcdef_" for char in run_id):
            raise ValueError("Mã lượt huấn luyện không hợp lệ.")
        return self.root / run_id

    def start(self, files, metadata_path=None, base_output=None, append=False, device="auto"):
        if not files:
            raise ValueError("Hãy tải ZIP bộ ảnh hoặc nhiều ảnh kèm CSV nhãn trước khi bắt đầu.")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Thiết bị huấn luyện không hợp lệ.")
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise ValueError("Đang có một lượt huấn luyện. Chờ hoàn tất hoặc dừng lượt hiện tại trước.")
            run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
            output = self.output_for(run_id)
            output.mkdir(parents=True, exist_ok=False)
            self.current_run_id = run_id
            self.process = None
            self.cancel_requested = threading.Event()
            write_json(output / "job.json", {
                "state": "preparing", "run_id": run_id,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "device": device, "mode": "append" if append else "new",
            })
            self.thread = threading.Thread(
                target=self._work,
                args=(run_id, list(files), metadata_path, Path(base_output) if base_output else None, append, device),
                daemon=True, name=f"retrain-{run_id}",
            )
            self.thread.start()
            return run_id

    def _set_state(self, output, state, **details):
        job = read_json(output / "job.json")
        job.update(state=state, **details)
        write_json(output / "job.json", job)

    def _checkpoint(self, base_output):
        if base_output is not None and is_complete(base_output):
            manifest = read_json(base_output / "manifest.json")
            checkpoint = (base_output / manifest["checkpoint"]).resolve()
            if sha256_file(checkpoint) != manifest["checkpoint_sha256"]:
                raise ValueError("Checkpoint ViT của mô hình đang chọn đã thay đổi. Hãy khôi phục checkpoint trước khi train.")
        else:
            checkpoint = DEFAULT_CHECKPOINT
        if not checkpoint.is_file():
            raise ValueError("Chưa có checkpoint ViT trên máy. Hãy tải gói mô hình của dự án trước.")
        return checkpoint

    def _work(self, run_id, files, metadata_path, base_output, append, device):
        output = self.output_for(run_id)
        try:
            checkpoint = self._checkpoint(base_output)
            base_splits = None
            if append:
                if base_output is None or not is_complete(base_output):
                    raise ValueError("Cần chọn một mô hình đã hoàn tất trước khi bổ sung dữ liệu vào train hiện tại.")
                base_splits = base_output / "splits"
            splits, _ = prepare_uploaded_dataset(files, metadata_path, output / "dataset", base_splits=base_splits,
                                                 cancel_check=self.cancel_requested.is_set)
            if self.cancel_requested.is_set():
                self._set_state(output, "cancelled")
                return
            command = [
                sys.executable, "-m", "skin_vit", "train",
                "--checkpoint", str(checkpoint), "--splits", str(splits),
                "--output", str(output), "--device", device,
                "--batch-size", "16", "--workers", "0", "--threads", "4", "--seed", "42",
            ]
            environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            with (output / "training.log").open("w", encoding="utf-8") as log:
                with self.lock:
                    if self.cancel_requested.is_set():
                        self._set_state(output, "cancelled")
                        return
                    self.process = subprocess.Popen(
                        command, cwd=str(PROJECT), env=environment, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    process = self.process
                self._set_state(output, "running", pid=process.pid)
                exit_code = process.wait()
            if self.cancel_requested.is_set() and not is_complete(output):
                self._set_state(output, "cancelled")
            elif exit_code == 0 and is_complete(output):
                self._set_state(output, "complete")
            else:
                status = read_json(output / "status.json")
                self._set_state(output, "failed", error=status.get("error") or f"Tiến trình train dừng với mã {exit_code}. Xem nhật ký bên dưới.")
        except Exception as error:
            with (output / "training.log").open("a", encoding="utf-8") as log:
                traceback.print_exc(file=log)
            self._set_state(output, "cancelled" if self.cancel_requested.is_set() else "failed", error=str(error))

    def cancel(self, run_id):
        with self.lock:
            output = self.output_for(run_id)
            if run_id != self.current_run_id or self.thread is None or not self.thread.is_alive():
                raise ValueError("Lượt này đã kết thúc hoặc không thuộc phiên ứng dụng hiện tại.")
            if is_complete(output):
                return
            self.cancel_requested.set()
            self._set_state(output, "cancelling")
            if self.process is not None and self.process.poll() is None:
                if sys.platform == "win32":
                    # The Windows venv redirector can own a separate Python
                    # child. Stop this job's tree so training cannot outlive it.
                    subprocess.run(
                        ["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False,
                    )
                else:
                    self.process.terminate()

    def snapshot(self, run_id):
        output = self.output_for(run_id)
        job = read_json(output / "job.json")
        status = read_json(output / "status.json")
        state = job.get("state", "failed")
        if state not in {"cancelled", "cancelling", "failed"}:
            if status.get("status") == "complete" and is_complete(output):
                state = "complete"
            elif status.get("status") == "failed":
                state = "failed"
        log_path = output / "training.log"
        log = ""
        if log_path.is_file():
            with log_path.open("rb") as handle:
                handle.seek(max(0, log_path.stat().st_size - 12_000))
                log = handle.read().decode("utf-8", errors="replace")
        return {
            "run_id": run_id, "state": state,
            "progress": 100 if state == "complete" else status.get("progress", 0),
            "message": status.get("message", "Đang kiểm tra ảnh và chuẩn bị bộ dữ liệu…"),
            "error": job.get("error") or status.get("error", ""),
            "dataset": read_json(output / "dataset/dataset.json"), "log": log,
        }

    def completed_runs(self):
        if not self.root.is_dir():
            return []
        return [
            path for path in sorted(self.root.iterdir(), reverse=True)
            if path.is_dir() and is_complete(path)
            and read_json(path / "job.json").get("state") not in {"failed", "cancelled", "cancelling"}
        ]
