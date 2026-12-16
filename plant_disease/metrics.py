# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Accuracy, macro-F1, and the confusion matrix.

These are implemented with NumPy so training does not depend on scikit-learn.
Macro-F1 gives every class the same weight, which matters here because the
largest class has about 36 times more images than the smallest.
"""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    if len(y_true):
        np.add.at(matrix, (y_true.astype(np.int64), y_pred.astype(np.int64)), 1)
    return matrix


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return float(precision), float(recall), float(f1)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    scores = []
    for label in range(num_classes):
        tp = matrix[label, label]
        fp = matrix[:, label].sum() - tp
        fn = matrix[label, :].sum() - tp
        scores.append(_prf(tp, fp, fn)[2])
    return float(np.mean(scores)) if scores else 0.0


def classification_scores(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]
) -> tuple[dict, np.ndarray]:
    matrix = confusion_matrix(y_true, y_pred, len(class_names))
    report: dict = {}
    precisions, recalls, f1_scores, supports = [], [], [], []
    for index, name in enumerate(class_names):
        tp = matrix[index, index]
        fp = matrix[:, index].sum() - tp
        fn = matrix[index, :].sum() - tp
        support = int(matrix[index, :].sum())
        precision, recall, f1 = _prf(tp, fp, fn)
        report[name] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        supports.append(support)
    total = int(sum(supports))
    weights = np.array(supports, dtype=np.float64)
    weights = weights / total if total else weights

    def _average(values: list[float], weighted: bool) -> float:
        array = np.array(values, dtype=np.float64)
        if weighted:
            return float(np.dot(array, weights))
        return float(array.mean()) if len(array) else 0.0

    report["macro avg"] = {
        "precision": _average(precisions, False),
        "recall": _average(recalls, False),
        "f1-score": _average(f1_scores, False),
        "support": total,
    }
    report["weighted avg"] = {
        "precision": _average(precisions, True),
        "recall": _average(recalls, True),
        "f1-score": _average(f1_scores, True),
        "support": total,
    }
    report["accuracy"] = accuracy(y_true, y_pred)
    return report, matrix
