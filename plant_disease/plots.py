# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Figures for the midterm notebook."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image

from plant_disease.labels import DISPLAY_NAMES, MODEL_COLORS, pretty_class


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": 160,
            "axes.titleweight": "semibold",
        }
    )


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def class_balance(records: list[dict], class_names: list[str], path: Path) -> None:
    counts = np.zeros(len(class_names), dtype=int)
    for record in records:
        counts[record["label"]] += 1
    order = np.argsort(counts)
    labels = [pretty_class(class_names[i]) for i in order]
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.barh(labels, counts[order], color="#0f766e")
    ax.set_xlabel("Number of images")
    ax.set_title("PlantVillage is imbalanced across the 38 classes")
    save(fig, path)


def sample_grid(records: list[dict], class_names: list[str], path: Path, seed: int = 0) -> None:
    """One photo from twelve classes that cover different crops and symptoms."""
    wanted = [
        "Apple___Apple_scab",
        "Tomato___Late_blight",
        "Corn_(maize)___Common_rust_",
        "Grape___Black_rot",
        "Potato___Early_blight",
        "Orange___Haunglongbing_(Citrus_greening)",
        "Squash___Powdery_mildew",
        "Pepper,_bell___Bacterial_spot",
        "Strawberry___Leaf_scorch",
        "Tomato___healthy",
        "Soybean___healthy",
        "Grape___healthy",
    ]
    by_name: dict[str, list[dict]] = {}
    for record in records:
        by_name.setdefault(record["class_name"], []).append(record)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax, name in zip(axes.ravel(), wanted):
        group = by_name[name]
        record = group[int(rng.integers(0, len(group)))]
        ax.imshow(Image.open(record["path"]).convert("RGB"))
        ax.set_title(pretty_class(class_names[record["label"]]), fontsize=11)
        ax.axis("off")
    fig.suptitle("Laboratory leaf photos: the symptom is usually obvious", fontsize=16)
    fig.tight_layout()
    save(fig, path)


def training_curves(histories: dict[str, list[dict]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model_name, rows in histories.items():
        epochs = np.arange(1, len(rows) + 1)
        color = MODEL_COLORS[model_name]
        label = DISPLAY_NAMES[model_name]
        axes[0].plot(epochs, [row["val_loss"] for row in rows], color=color, label=label, linewidth=2)
        axes[1].plot(
            epochs, [row["val_macro_f1"] for row in rows], color=color, label=label, linewidth=2
        )
    axes[0].set_title("Validation loss")
    axes[1].set_title("Validation macro-F1")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend(frameon=False)
    # Mark the switch from a frozen trunk to full fine-tuning, when a run has both.
    for rows in histories.values():
        for index in range(1, len(rows)):
            if rows[index]["phase"] == "finetune" and rows[index - 1]["phase"] != "finetune":
                for ax in axes:
                    ax.axvline(index + 0.5, color="#9ca3af", linestyle="--", linewidth=1)
                axes[1].text(
                    index + 0.6,
                    0.02,
                    "fine-tune",
                    transform=axes[1].get_xaxis_transform(),
                    color="#6b7280",
                    fontsize=10,
                )
                break
    fig.tight_layout()
    save(fig, path)


def metric_bars(rows: list[dict], path: Path) -> None:
    names = [DISPLAY_NAMES[row["model"]] for row in rows]
    x = np.arange(len(rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    accuracy = [row["test_accuracy"] * 100 for row in rows]
    f1 = [row["test_macro_f1"] * 100 for row in rows]
    colors_acc = [MODEL_COLORS[row["model"]] for row in rows]
    ax.bar(x - width / 2, accuracy, width, label="Accuracy", color=colors_acc, alpha=0.95)
    ax.bar(x + width / 2, f1, width, label="Macro-F1", color=colors_acc, alpha=0.45, edgecolor=colors_acc)
    ax.set_xticks(x, names)
    ax.set_ylabel("Test score (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Held-out test performance")
    ax.legend(frameon=False, loc="lower right")
    for index, (acc, score) in enumerate(zip(accuracy, f1)):
        ax.text(index - width / 2, acc - 4, f"{acc:.1f}", ha="center", va="top", color="white", fontsize=11, fontweight="semibold")
        ax.text(index + width / 2, score - 4, f"{score:.1f}", ha="center", va="top", color="white", fontsize=11, fontweight="semibold")
    save(fig, path)


def top_confusions(cm: np.ndarray, class_names: list[str], path: Path, k: int = 8) -> list[dict]:
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), i, j))
    pairs.sort(reverse=True)
    chosen = pairs[:k]
    payload = [
        {
            "count": count,
            "true": pretty_class(class_names[i]),
            "predicted": pretty_class(class_names[j]),
        }
        for count, i, j in chosen
    ]
    if not chosen:
        return payload
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"{item['true']}\n→ {item['predicted']}" for item in payload]
    ax.barh(labels[::-1], [item["count"] for item in payload][::-1], color="#b45309")
    ax.set_xlabel("Test images")
    ax.set_title("Most common confusions")
    save(fig, path)
    return payload


def confusion_heatmap(cm: np.ndarray, path: Path) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        normalized,
        ax=ax,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Share of true class"},
        xticklabels=False,
        yticklabels=False,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Row-normalized confusion matrix")
    save(fig, path)
