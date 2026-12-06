"""Điều phối thí nghiệm full fine-tuning ViT độc lập."""

import json
import time
from datetime import datetime, timezone

from ..files import write_json
from .setup import prepare_finetuning
from .loop import train_epochs
from .results import finish_finetuning


# Dieu phoi viec chuan bi, huan luyen va danh gia checkpoint ViT duoc chon.
def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    # Ghi trang thai hien tai va thoi gian da chay cua thi nghiem vao status.json.
    def status(**values):
        values.update(updated_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - started)
        write_json(output / "status.json", values)
    try:
        status(status="preparing")
        model, device, frames, loaders, protocol, checkpoint_hash, dtype, trainable = prepare_finetuning(args, output)
        best_path, best_epoch, best_score, baseline, history = train_epochs(
            args, output, model, device, frames, loaders, protocol, dtype, trainable, status,
        )
        result = finish_finetuning(
            args, output, model, device, frames, loaders, checkpoint_hash, trainable, started,
            best_path, best_epoch, best_score, baseline, history, status,
        )
        status(status="complete", **result)
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as error:
        status(status="failed", error=f"{type(error).__name__}: {error}")
        raise
