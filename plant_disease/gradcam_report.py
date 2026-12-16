# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Grad-CAM panel for the midterm: correct calls, mistakes, and leaf attention."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from plant_disease.config import IMAGENET_MEAN, IMAGENET_STD, OUTPUT_DIR, get_device
from plant_disease.data import build_transforms, load_splits
from plant_disease.gradcam import GradCAM, attention_on_leaf, denormalize
from plant_disease.labels import DISPLAY_NAMES, pretty_class
from plant_disease.models import build_model, gradcam_target
from plant_disease.plots import save, set_style


def _pick_indices(y_true: np.ndarray, y_pred: np.ndarray, confidence: np.ndarray) -> list[int]:
    correct = np.where(y_true == y_pred)[0]
    wrong = np.where(y_true != y_pred)[0]
    chosen = []
    # Spread correct examples across different true classes.
    seen_classes = set()
    order = correct[np.argsort(-confidence[correct])] if len(correct) else []
    for index in order:
        label = int(y_true[index])
        if label in seen_classes:
            continue
        seen_classes.add(label)
        chosen.append(int(index))
        if len(chosen) == 4:
            break
    if len(wrong):
        hardest = wrong[np.argsort(-confidence[wrong])]
        chosen.extend(int(i) for i in hardest[:2])
    return chosen


def _overlay(rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heatmap = plt.cm.jet(cam)[..., :3]
    return np.clip(0.55 * rgb + 0.45 * heatmap, 0, 1)


def run_gradcam(model_name: str | None = None) -> dict:
    set_style()
    candidates = []
    for name in ("efficientnet_b0", "resnet50", "baseline"):
        metrics_path = OUTPUT_DIR / name / "test_metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
            if metrics.get("full_data", True):
                candidates.append(metrics)
    if model_name is None:
        if not candidates:
            raise FileNotFoundError("Train a model before running Grad-CAM.")
        model_name = max(candidates, key=lambda row: row["test_macro_f1"])["model"]

    device = get_device()
    run_dir = OUTPUT_DIR / model_name
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    model = build_model(
        model_name,
        num_classes=len(class_names),
        pretrained=False,
        dropout=checkpoint.get("dropout", 0.3),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    splits = load_splits()
    predictions = np.load(run_dir / "predictions.npz")
    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    confidence = predictions["confidence"]
    test_records = splits["test"]
    if len(test_records) != len(y_true):
        raise RuntimeError(
            "Prediction file does not match the current test split. Re-run evaluation."
        )

    indices = _pick_indices(y_true, y_pred, confidence)
    transform = build_transforms(checkpoint.get("image_size", 224), train=False, augment=False)
    cam_extractor = GradCAM(model, gradcam_target(model, model_name))

    figure_dir = OUTPUT_DIR / "gradcam"
    figure_dir.mkdir(parents=True, exist_ok=True)
    columns = 3
    fig, axes = plt.subplots(
        len(indices),
        columns,
        figsize=(11.2, 2.85 * len(indices)),
        constrained_layout=True,
    )
    if len(indices) == 1:
        axes = np.array([axes])
    scores = []
    for row, index in enumerate(indices):
        record = test_records[index]
        rgb_image = Image.open(record["path"]).convert("RGB")
        tensor = transform(rgb_image).unsqueeze(0).to(device)
        cam, _pred, _logits = cam_extractor(tensor)
        cam = cam[0]
        rgb = denormalize(tensor[0], IMAGENET_MEAN, IMAGENET_STD)
        score = attention_on_leaf(cam, rgb)
        true_name = pretty_class(class_names[int(y_true[index])])
        pred_name = pretty_class(class_names[int(y_pred[index])])
        correct = int(y_true[index]) == int(y_pred[index])
        scores.append(
            {
                "true": true_name,
                "predicted": pred_name,
                "correct": correct,
                "confidence": float(confidence[index]),
                "leaf_attention": score,
                "path": record["path"],
            }
        )
        title = "Correct" if correct else "Mistake"
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"{title}\n{true_name}", fontsize=9, loc="left")
        axes[row, 1].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[row, 1].set_title("Grad-CAM", fontsize=9)
        axes[row, 2].imshow(_overlay(rgb, cam))
        axes[row, 2].set_title(f"{pred_name}\nleaf attention {score:.0%}", fontsize=9)
        for col in range(columns):
            axes[row, col].axis("off")

    cam_extractor.close()
    fig.suptitle(f"Grad-CAM — {DISPLAY_NAMES[model_name]}", fontsize=16)
    save(fig, figure_dir / "panel.png")

    summary = {
        "model": model_name,
        "display_name": DISPLAY_NAMES[model_name],
        "mean_leaf_attention": float(np.mean([item["leaf_attention"] for item in scores])),
        "examples": scores,
        "reading": (
            "Leaf attention is the share of Grad-CAM mass that is not the plain "
            "backdrop. A high value means the explanation sits on the leaf. It does "
            "not prove the model is using the lesion rather than leaf shape or color, "
            "and laboratory backgrounds make that distinction easier than a field photo."
        ),
    }
    (figure_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Grad-CAM on {DISPLAY_NAMES[model_name]}: "
        f"mean leaf attention {summary['mean_leaf_attention']:.1%}"
    )
    return summary


def main() -> None:
    run_gradcam()


if __name__ == "__main__":
    main()
