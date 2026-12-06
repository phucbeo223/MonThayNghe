"""Trạng thái từng bước để giao diện theo dõi tiến trình huấn luyện."""

from ..files import write_json


def report_progress(output, progress, message):
    write_json(output / "status.json", {
        "status": "running", "progress": progress, "message": message,
    })
