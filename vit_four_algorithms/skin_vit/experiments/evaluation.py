"""Dataset có nhãn, đánh giá ViT và lưu checkpoint nguyên tử."""

import numpy as np
import torch
from torch import nn

from ..config import LABELS
from ..data.images import ImageRows
from ..evaluation.metrics import metrics


class LabeledImages(ImageRows):
    def __init__(self, frame):
        super().__init__(frame)
        self.targets = [LABELS.index(label) for label in frame.dx]

    def __getitem__(self, index):
        return super().__getitem__(index), self.targets[index]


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


def save_weights(model, path):
    temporary = path.with_suffix(".tmp.pth")
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(path)
