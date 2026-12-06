"""Vòng lặp AdamW, tích lũy gradient và early stopping theo validation."""

import time
import pandas as pd
import torch
from torch import nn

from ..files import write_json
from .evaluation import evaluate, save_weights


# Huan luyen ViT theo epoch, tich luy gradient va giu checkpoint co Macro-F1 validation cao nhat.
def train_epochs(args, output, model, device, frames, loaders, protocol, dtype, trainable, status):
    print(f"GPU: {protocol['hardware']}. Trainable: {trainable:,}/{protocol['total_parameters']:,}. Frozen: 0.", flush=True)
    print(f"Max epochs={args.epochs}, patience={args.patience}, min_delta={args.min_delta}, effective batch={protocol['effective_batch_size']}", flush=True)
    status(status="baseline_validation", epoch=0)
    baseline, _, _ = evaluate(model, loaders["validation"], device)
    best_score = reference = baseline["macro_f1"]
    best_epoch, stale = 0, 0
    best_path = output / "best_model.pth"
    save_weights(model, best_path)
    write_json(output / "baseline_validation.json", baseline)
    print(f"Epoch 0 validation: Accuracy={baseline['accuracy']:.4%}, Macro-F1={best_score:.4%}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=1024)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    # Verify that the first optimizer update really changes the backbone and head.
    probes = {name: parameter for name, parameter in model.named_parameters() if name in ("blocks.0.attn.qkv.weight", "head.weight")}
    before_update = {name: parameter.detach().cpu().clone() for name, parameter in probes.items()}
    checked_update = False
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, updates = 0.0, 0
        for step, (images, targets) in enumerate(loaders["train"]):
            group_start = (step // args.accumulation) * args.accumulation * args.batch_size
            group_size = min(args.accumulation * args.batch_size, len(frames["train"]) - group_start)
            with torch.autocast("cuda", dtype=dtype):
                logits = model(images.to(device, non_blocking=True))
                loss = nn.functional.cross_entropy(logits.float(), targets.to(device), reduction="sum")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite train loss")
            scaler.scale(loss / group_size).backward()
            loss_sum += loss.item()
            if (step + 1) % args.accumulation == 0 or step + 1 == len(loaders["train"]):
                scaler.unscale_(optimizer)
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError("Non-finite gradient norm")
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    updates += 1
                optimizer.zero_grad(set_to_none=True)
                if updates and not checked_update:
                    changes = {name: float((parameter.detach().cpu() - before_update[name]).abs().max()) for name, parameter in probes.items()}
                    if not changes or any(value == 0 for value in changes.values()):
                        raise RuntimeError(f"Expected real backbone/head updates: {changes}")
                    write_json(output / "verified_first_update.json", changes)
                    print(f"Verified real backbone/head update: {changes}", flush=True)
                    checked_update = True
                    del before_update
            if (step + 1) % 50 == 0 or step + 1 == len(loaders["train"]):
                seen = min((step + 1) * args.batch_size, len(frames["train"]))
                status(status="training", epoch=epoch, max_epochs=args.epochs, samples_seen=seen,
                       train_samples=len(frames["train"]), train_loss=loss_sum / seen,
                       best_epoch=best_epoch, best_validation_macro_f1=best_score, stale_epochs=stale)
                print(f"Epoch {epoch}/{args.epochs}: {seen}/{len(frames['train'])}, loss={loss_sum / seen:.5f}", flush=True)
        if updates == 0:
            raise RuntimeError("No optimizer update completed")
        status(status="validation", epoch=epoch, best_epoch=best_epoch, best_validation_macro_f1=best_score)
        val, _, _ = evaluate(model, loaders["validation"], device)
        if val["macro_f1"] > best_score:
            best_score, best_epoch = val["macro_f1"], epoch
            save_weights(model, best_path)
        if val["macro_f1"] > reference + args.min_delta:
            reference, stale = val["macro_f1"], 0
        else:
            stale += 1
        history.append({"epoch": epoch, "train_loss": loss_sum / len(frames["train"]),
                        **{f"validation_{key}": value for key, value in val.items()},
                        "learning_rate": optimizer.param_groups[0]["lr"], "optimizer_updates": updates,
                        "epoch_seconds": time.perf_counter() - epoch_started, "stale_epochs": stale})
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        write_json(output / "selection.json", {"best_epoch": best_epoch, "best_validation_macro_f1": best_score})
        print(f"Epoch {epoch}: train_loss={history[-1]['train_loss']:.5f}, val Macro-F1={val['macro_f1']:.4%}, best={best_score:.4%} @ {best_epoch}, patience={stale}/{args.patience}", flush=True)
        scheduler.step()
        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break
    return best_path, best_epoch, best_score, baseline, history
