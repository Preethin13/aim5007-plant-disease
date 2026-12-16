# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Evaluate a PlantVillage model on the PlantDoc field photographs.

PlantDoc is an external test set. The model is not trained on it. Folder names
are mapped onto the 38 PlantVillage classes. Accuracy counts every image.
Macro-F1 is averaged over the PlantDoc classes that actually appear.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from plant_disease.config import DATA_DIR, OUTPUT_DIR, get_device
from plant_disease.data import build_transforms
from plant_disease.labels import CLASS_TO_INDEX, pretty_class
from plant_disease.metrics import confusion_matrix
from plant_disease.models import build_model

PLANTDOC_ROOT = DATA_DIR / "plantdoc"
PLANTDOC_TO_CLASS = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf": "Tomato___healthy",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
}


class _Images(Dataset):
    def __init__(self, records: list[dict], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record["path"]).convert("RGB")
        return self.transform(image), record["label"]


def plantdoc_records(split: str = "test") -> tuple[list[dict], list[str]]:
    root = PLANTDOC_ROOT / split
    if not root.exists():
        raise FileNotFoundError(f"Missing {root}. The PlantDoc repository belongs in data/plantdoc.")
    skipped: list[str] = []
    records: list[dict] = []
    folders = sorted(path for path in root.iterdir() if path.is_dir())
    unknown = [path.name for path in folders if path.name not in PLANTDOC_TO_CLASS]
    if unknown:
        raise ValueError(f"Unmapped PlantDoc classes: {unknown}")
    for folder in folders:
        label = CLASS_TO_INDEX[PLANTDOC_TO_CLASS[folder.name]]
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception:
                skipped.append(str(path))
                continue
            records.append({"path": str(path), "label": label, "folder": folder.name})
    return records, skipped


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> float:
    matrix = confusion_matrix(y_true, y_pred, num_classes=38)
    scores = []
    for label in labels:
        support = int(matrix[label, :].sum())
        if support == 0:
            continue
        tp = matrix[label, label]
        fp = matrix[:, label].sum() - tp
        fn = matrix[label, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(
            (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        )
    return float(np.mean(scores)) if scores else 0.0


def evaluate_run(run_dir: Path, model_name: str, force: bool = False) -> dict:
    slug = run_dir.name if run_dir.parent == OUTPUT_DIR else f"{run_dir.parent.name}_{run_dir.name}"
    out_dir = OUTPUT_DIR / "plantdoc"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slug}.json"
    if out_path.exists() and not force:
        print(f"skipping PlantDoc eval: {out_path} exists")
        return json.loads(out_path.read_text())

    device = get_device()
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model = build_model(
        model_name,
        num_classes=len(checkpoint["class_names"]),
        pretrained=False,
        dropout=checkpoint.get("dropout", 0.3),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    records, skipped = plantdoc_records("test")
    transform = build_transforms(checkpoint.get("image_size", 224), train=False, augment=False)
    loader = DataLoader(_Images(records, transform), batch_size=32, shuffle=False, num_workers=0)
    true_all: list[int] = []
    pred_all: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            pred_all.extend(logits.argmax(dim=1).cpu().tolist())
            true_all.extend(labels.tolist())
    y_true = np.array(true_all)
    y_pred = np.array(pred_all)
    present = sorted(set(int(label) for label in y_true))
    per_class = []
    for label in present:
        mask = y_true == label
        per_class.append(
            {
                "class": pretty_class(checkpoint["class_names"][label]),
                "support": int(mask.sum()),
                "recall": float((y_pred[mask] == label).mean()),
            }
        )
    per_class.sort(key=lambda row: (row["recall"], -row["support"]))
    result = {
        "run": str(run_dir.relative_to(OUTPUT_DIR)),
        "model": model_name,
        "split": "test",
        "images": int(len(y_true)),
        "skipped_unreadable": skipped,
        "classes": len(present),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": _macro_f1(y_true, y_pred, present),
        "lowest_recall": per_class[:5],
    }
    out_path.write_text(json.dumps(result, indent=2))
    print(
        f"PlantDoc {result['run']}: n={result['images']}  "
        f"acc {result['accuracy']:.4f}  macro-F1 {result['macro_f1']:.4f}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one checkpoint on PlantDoc")
    parser.add_argument("--run", required=True, help="Run directory under outputs/")
    parser.add_argument("--model", required=True, choices=["baseline", "resnet50", "efficientnet_b0"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    evaluate_run(OUTPUT_DIR / args.run, args.model, force=args.force)


if __name__ == "__main__":
    main()
