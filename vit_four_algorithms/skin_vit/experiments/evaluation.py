"""Dataset có nhãn, đánh giá ViT và lưu checkpoint nguyên tử."""

import numpy as np
import torch
from torch import nn

from ..config import LABELS
from ..data.images import ImageRows
from ..evaluation.metrics import metrics


class LabeledImages(ImageRows):
    # Chuan bi danh sach anh va doi nhan chu thanh chi so lop de tinh loss.
    def __init__(self, frame):
        super().__init__(frame)
        self.targets = [LABELS.index(label) for label in frame.dx]

    # Tra ve tensor anh va chi so nhan tuong ung tai vi tri index.
    def __getitem__(self, index):
        return super().__getitem__(index), self.targets[index]


# Cham ViT tren tap anh co nhan, tra ve cac chi so, loss, nhan du doan va logits.
@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    logits, targets = [], []
    loss_sum = 0.0
    for images, labels in loader:
        output = model(images.to(device, non_blocking=True)).float()
        loss_sum += nn.functional.cross_entropy(
            output, labels.to(device), reduction="sum"
        ).item()
        logits.append(output.cpu().numpy())
        targets.extend(labels.tolist())
    logits = np.concatenate(logits)
    actual = np.asarray(LABELS)[targets]
    prediction = np.asarray(LABELS)[logits.argmax(axis=1)]
    return {**metrics(actual, prediction), "loss": loss_sum / len(actual)}, prediction, logits


# Luu trong so vao file tam roi thay checkpoint dich sau khi ghi xong.
def save_weights(model, path):
    temporary = path.with_suffix(".tmp.pth")
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(path)
