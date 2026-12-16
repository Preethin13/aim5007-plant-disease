# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Grad-CAM leaf attention on one test image from each PlantVillage class.

Leaf attention is the share of the heatmap that falls off the plain laboratory
background. It does not show that the model used the lesion rather than the
leaf shape.
"""

from __future__ import annotations

import json
import random

import numpy as np
import torch
from PIL import Image

from plant_disease.config import IMAGENET_MEAN, IMAGENET_STD, OUTPUT_DIR, get_device
from plant_disease.data import build_transforms, load_splits
from plant_disease.gradcam import GradCAM, attention_on_leaf, denormalize
from plant_disease.labels import pretty_class
from plant_disease.models import build_model, gradcam_target


def main() -> None:
    out_path = OUTPUT_DIR / "gradcam" / "attention.json"
    if out_path.exists():
        print(f"skipping Grad-CAM sample: {out_path} exists")
        return

    device = get_device()
    model_name = "efficientnet_b0"
    checkpoint = torch.load(
        OUTPUT_DIR / model_name / "best.pt", map_location=device, weights_only=False
    )
    model = build_model(model_name, 38, pretrained=False, dropout=checkpoint.get("dropout", 0.3))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    transform = build_transforms(224, train=False, augment=False)
    extractor = GradCAM(model, gradcam_target(model, model_name))

    splits = load_splits()
    by_class: dict[int, list[dict]] = {}
    for record in splits["test"]:
        by_class.setdefault(record["label"], []).append(record)
    rng = random.Random(0)
    chosen = []
    for label in sorted(by_class):
        chosen.append(rng.choice(by_class[label]))

    predictions = np.load(OUTPUT_DIR / model_name / "predictions.npz")
    errors = []
    for index, (true, pred) in enumerate(zip(predictions["y_true"], predictions["y_pred"])):
        if int(true) != int(pred):
            errors.append(splits["test"][index])
    rng.shuffle(errors)
    seen = {record["path"] for record in chosen}
    for record in errors:
        if record["path"] in seen:
            continue
        chosen.append(record)
        seen.add(record["path"])
        if len(chosen) >= 38 + 12:
            break

    rows = []
    for record in chosen:
        image = Image.open(record["path"]).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        cam, pred_index, logits = extractor(tensor)
        probability = torch.softmax(logits, dim=1)[0, pred_index].item()
        rgb = denormalize(tensor[0], IMAGENET_MEAN, IMAGENET_STD)
        score = attention_on_leaf(cam[0], rgb)
        rows.append(
            {
                "true": pretty_class(checkpoint["class_names"][record["label"]]),
                "predicted": pretty_class(checkpoint["class_names"][pred_index]),
                "correct": pred_index == record["label"],
                "confidence": float(probability),
                "leaf_attention": score,
            }
        )
    extractor.close()
    correct = [row["leaf_attention"] for row in rows if row["correct"]]
    incorrect = [row["leaf_attention"] for row in rows if not row["correct"]]
    summary = {
        "model": model_name,
        "images": len(rows),
        "correct_images": len(correct),
        "incorrect_images": len(incorrect),
        "mean_leaf_attention": float(np.mean([row["leaf_attention"] for row in rows])),
        "mean_leaf_attention_correct": float(np.mean(correct)) if correct else None,
        "mean_leaf_attention_incorrect": float(np.mean(incorrect)) if incorrect else None,
        "examples": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(
        f"Grad-CAM n={summary['images']}  mean leaf attention {summary['mean_leaf_attention']:.3f}  "
        f"correct {summary['mean_leaf_attention_correct']:.3f}  "
        f"incorrect {summary['mean_leaf_attention_incorrect']:.3f}"
    )


if __name__ == "__main__":
    main()
