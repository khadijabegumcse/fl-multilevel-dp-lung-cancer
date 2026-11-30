"""Evaluation metrics and figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset


@torch.no_grad()
def predict(model: torch.nn.Module, dataset: Dataset, batch_size: int, device: torch.device):
    model.eval()
    probs, labels, loss_sum = [], [], 0.0
    for x, y in DataLoader(dataset, batch_size=batch_size):
        logits = model(x.to(device))
        loss_sum += float(F.cross_entropy(logits, y.to(device), reduction="sum"))
        probs.append(logits.softmax(1).cpu())
        labels.append(y)
    p, y = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    return p, y, loss_sum / len(y)


def metrics(prob: np.ndarray, y: np.ndarray, loss: float) -> dict:
    pred = prob.argmax(1)
    out = {"loss": loss, "accuracy": accuracy_score(y, pred),
           "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}
    try:
        if prob.shape[1] == 2:
            out["auc"] = roc_auc_score(y, prob[:, 1])
        else:
            out["auc"] = roc_auc_score(y, prob, multi_class="ovr", labels=list(range(prob.shape[1])))
    except ValueError:  # a class missing from the test labels
        out["auc"] = float("nan")
    return {k: float(v) for k, v in out.items()}


def report(prob: np.ndarray, y: np.ndarray, classes: list[str]) -> str:
    return classification_report(y, prob.argmax(1), labels=list(range(len(classes))),
                                 target_names=classes, zero_division=0)


def save_confusion_matrix(prob: np.ndarray, y: np.ndarray, classes: list[str], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y, prob.argmax(1), labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 2, 1.2 * len(classes) + 1.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
