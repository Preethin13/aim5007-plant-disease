# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Training and evaluation loops.

Checkpoint choice uses validation macro-F1 only. The test set is scored once,
after that choice is locked.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from plant_disease.metrics import accuracy, macro_f1


@dataclass
class EpochStats:
    loss: float
    accuracy: float
    macro_f1: float
    images: int
    seconds: float


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    num_classes: int,
    limit_batches: int | None,
    desc: str,
) -> tuple[EpochStats, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    losses = []
    labels_all = []
    preds_all = []
    seen = 0
    start = time.perf_counter()

    iterator = tqdm(loader, desc=desc, leave=False)
    for batch_index, (images, labels) in enumerate(iterator):
        if limit_batches is not None and batch_index >= limit_batches:
            break
        images = images.to(device)
        labels = labels.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        preds = logits.argmax(dim=1)
        batch_size = labels.size(0)
        losses.append(loss.item() * batch_size)
        labels_all.append(labels.detach().cpu().numpy())
        preds_all.append(preds.detach().cpu().numpy())
        seen += batch_size
        iterator.set_postfix(loss=f"{loss.item():.3f}")

    y_true = np.concatenate(labels_all) if labels_all else np.array([], dtype=np.int64)
    y_pred = np.concatenate(preds_all) if preds_all else np.array([], dtype=np.int64)
    seconds = time.perf_counter() - start
    if seen == 0:
        raise RuntimeError("No batches were evaluated. Check the dataloader.")
    stats = EpochStats(
        loss=float(np.sum(losses) / seen),
        accuracy=accuracy(y_true, y_pred),
        macro_f1=macro_f1(y_true, y_pred, num_classes),
        images=seen,
        seconds=seconds,
    )
    return stats, y_true, y_pred


def train_one_epoch(
    model, loader, criterion, optimizer, device, num_classes, limit_batches, desc
) -> EpochStats:
    stats, _, _ = _run_epoch(
        model, loader, criterion, device, optimizer, num_classes, limit_batches, desc
    )
    return stats


@torch.inference_mode()
def evaluate(model, loader, criterion, device, num_classes, limit_batches, desc):
    return _run_epoch(
        model, loader, criterion, device, None, num_classes, limit_batches, desc
    )


def collect_predictions(model, loader, device, limit_batches: int | None = None):
    """Return labels, predictions, and the probability of the predicted class."""
    model.eval()
    labels_all = []
    preds_all = []
    conf_all = []
    seen_batches = 0
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="predict", leave=False):
            if limit_batches is not None and seen_batches >= limit_batches:
                break
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            confidence, preds = probs.max(dim=1)
            labels_all.append(labels.numpy())
            preds_all.append(preds.cpu().numpy())
            conf_all.append(confidence.cpu().numpy())
            seen_batches += 1
    return (
        np.concatenate(labels_all),
        np.concatenate(preds_all),
        np.concatenate(conf_all),
    )
