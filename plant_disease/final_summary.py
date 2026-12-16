# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Collect the three-seed runs and ablations into one summary and three figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plant_disease.config import OUTPUT_DIR
from plant_disease.plots import save, set_style

SEEDS = (42, 7, 123)
MODELS = ("baseline", "resnet50", "efficientnet_b0")
MODEL_LABELS = {
    "baseline": "CNN from scratch",
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
}
ABLATIONS = (
    ("pretrained", "ImageNet, full fine-tune"),
    ("scratch", "No pretraining"),
    ("noaug", "No augmentation"),
    ("noweight", "No class weights"),
    ("head", "Classifier only"),
    ("last", "Last stage only"),
    ("n50", "At most 50 training images per class"),
    ("n200", "At most 200 training images per class"),
    ("strong", "Stronger augmentation"),
)


def main_dir(model: str, seed: int) -> Path:
    if seed == 42:
        return OUTPUT_DIR / model
    return OUTPUT_DIR / "final" / f"{model}_seed{seed}"


def ablation_dir(name: str, seed: int) -> Path:
    if name == "pretrained":
        return main_dir("efficientnet_b0", seed)
    return OUTPUT_DIR / "ablation" / f"{name}_s{seed}"


def plantdoc_path(run_dir: Path) -> Path:
    slug = run_dir.name if run_dir.parent == OUTPUT_DIR else f"{run_dir.parent.name}_{run_dir.name}"
    return OUTPUT_DIR / "plantdoc" / f"{slug}.json"


def _load_metrics(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def _mean_std(values: list[float]) -> dict:
    array = np.array(values, dtype=np.float64)
    return {
        "values": [float(value) for value in array],
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "n": int(len(array)),
    }


def _metric_group(dirs: list[Path], key_acc: str = "test_accuracy", key_f1: str = "test_macro_f1") -> dict:
    rows = [_load_metrics(path / "test_metrics.json") for path in dirs]
    return {
        "accuracy": _mean_std([row[key_acc] for row in rows]),
        "macro_f1": _mean_std([row[key_f1] for row in rows]),
    }


def _plantdoc_group(dirs: list[Path]) -> dict:
    rows = [_load_metrics(plantdoc_path(path)) for path in dirs]
    return {
        "images": rows[0]["images"],
        "classes": rows[0]["classes"],
        "accuracy": _mean_std([row["accuracy"] for row in rows]),
        "macro_f1": _mean_std([row["macro_f1"] for row in rows]),
    }


def collect() -> dict:
    missing = []
    for model in MODELS:
        for seed in SEEDS:
            path = main_dir(model, seed) / "test_metrics.json"
            if not path.exists():
                missing.append(str(path))
    for name, _label in ABLATIONS:
        if name == "pretrained":
            continue
        for seed in SEEDS:
            path = ablation_dir(name, seed) / "test_metrics.json"
            if not path.exists():
                missing.append(str(path))
    attention = OUTPUT_DIR / "gradcam" / "attention.json"
    if not attention.exists():
        missing.append(str(attention))
    for model in MODELS:
        for seed in SEEDS:
            path = plantdoc_path(main_dir(model, seed))
            if not path.exists():
                missing.append(str(path))
    for seed in SEEDS:
        path = plantdoc_path(ablation_dir("strong", seed))
        if not path.exists():
            missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing results:\n" + "\n".join(missing))

    summary = {
        "seeds": list(SEEDS),
        "main": {},
        "ablations": [],
        "plantdoc": {},
        "attention": json.loads(attention.read_text()),
    }
    for model in MODELS:
        dirs = [main_dir(model, seed) for seed in SEEDS]
        block = _metric_group(dirs)
        block["label"] = MODEL_LABELS[model]
        block["plantdoc"] = _plantdoc_group(dirs)
        summary["main"][model] = block
    for name, label in ABLATIONS:
        dirs = [ablation_dir(name, seed) for seed in SEEDS]
        block = _metric_group(dirs)
        block["name"] = name
        block["label"] = label
        summary["ablations"].append(block)
    summary["plantdoc"]["strong"] = _plantdoc_group(
        [ablation_dir("strong", seed) for seed in SEEDS]
    )
    summary["plantdoc"]["standard"] = summary["main"]["efficientnet_b0"]["plantdoc"]
    return summary


def _pct(value: float) -> str:
    return f"{100 * value:.1f}"


def write_figures(summary: dict) -> None:
    set_style()
    out = OUTPUT_DIR / "final"
    out.mkdir(parents=True, exist_ok=True)

    labels = [summary["main"][model]["label"] for model in MODELS]
    means = [100 * summary["main"][model]["accuracy"]["mean"] for model in MODELS]
    errors = [100 * summary["main"][model]["accuracy"]["std"] for model in MODELS]
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    positions = np.arange(len(labels))
    axis.bar(positions, means, yerr=errors, color=["#6b7280", "#1d4e89", "#0f6e56"], capsize=4)
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("PlantVillage test accuracy, mean of three seeds")
    for position, mean in zip(positions, means):
        axis.text(position, mean - 6, f"{mean:.1f}", ha="center", va="top", color="white", fontsize=11)
    save(fig, out / "main_accuracy.png")

    rows = summary["ablations"]
    fig, axis = plt.subplots(figsize=(8.4, 5.2))
    y = np.arange(len(rows))
    axis.barh(
        y,
        [100 * row["accuracy"]["mean"] for row in rows],
        xerr=[100 * row["accuracy"]["std"] for row in rows],
        color="#1d4e89",
        capsize=3,
    )
    axis.set_yticks(y, [row["label"] for row in rows])
    axis.set_xlim(0, 100)
    axis.set_xlabel("PlantVillage test accuracy (%)")
    axis.set_title("EfficientNet-B0 ablations, mean of three seeds")
    axis.invert_yaxis()
    save(fig, out / "ablations.png")

    size_names = ["n50", "n200", "pretrained"]
    by_name = {row["name"]: row for row in rows}
    fig, axis = plt.subplots(figsize=(6.4, 4.2))
    xs = [50, 200, 996]
    ys = [100 * by_name[name]["accuracy"]["mean"] for name in size_names]
    yerr = [100 * by_name[name]["accuracy"]["std"] for name in size_names]
    axis.errorbar(xs, ys, yerr=yerr, marker="o", color="#0f6e56", capsize=4)
    axis.set_xticks(xs, ["At most 50", "At most 200", "Full training set"])
    axis.set_ylim(0, 100)
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Effect of training-set size")
    save(fig, out / "train_size.png")

    fig, axis = plt.subplots(figsize=(6.8, 4.2))
    names = ["Laboratory\n(PlantVillage)", "Field\n(PlantDoc)", "Field, stronger\naugmentation"]
    values = [
        100 * summary["main"]["efficientnet_b0"]["accuracy"]["mean"],
        100 * summary["plantdoc"]["standard"]["accuracy"]["mean"],
        100 * summary["plantdoc"]["strong"]["accuracy"]["mean"],
    ]
    errs = [
        100 * summary["main"]["efficientnet_b0"]["accuracy"]["std"],
        100 * summary["plantdoc"]["standard"]["accuracy"]["std"],
        100 * summary["plantdoc"]["strong"]["accuracy"]["std"],
    ]
    axis.bar(np.arange(3), values, yerr=errs, color=["#0f6e56", "#9a3412", "#1d4e89"], capsize=4)
    axis.set_xticks(np.arange(3), names)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Accuracy (%)")
    axis.set_title("EfficientNet-B0 on laboratory and field images")
    save(fig, out / "plantdoc.png")


def main() -> None:
    summary = collect()
    out = OUTPUT_DIR / "final" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    write_figures(summary)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
