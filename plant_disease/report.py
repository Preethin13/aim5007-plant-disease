# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Combine finished runs into one comparison figure and table."""

from __future__ import annotations

import json

from plant_disease.config import OUTPUT_DIR
from plant_disease.plots import metric_bars, set_style, training_curves


def write_comparison() -> list[dict]:
    rows = []
    histories = {}
    for model_name in ("baseline", "resnet50", "efficientnet_b0"):
        metrics_path = OUTPUT_DIR / model_name / "test_metrics.json"
        history_path = OUTPUT_DIR / model_name / "history.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
            if metrics.get("full_data", True):
                rows.append(metrics)
        if history_path.exists():
            history = json.loads(history_path.read_text())
            if history and metrics_path.exists():
                metrics = json.loads(metrics_path.read_text())
                if metrics.get("full_data", True):
                    histories[model_name] = history
    if not rows:
        print("no full-data results to compare yet")
        return []
    set_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "comparison.json").write_text(json.dumps(rows, indent=2))
    metric_bars(rows, OUTPUT_DIR / "comparison.png")
    if histories:
        training_curves(histories, OUTPUT_DIR / "training_curves.png")
    print(f"wrote comparison for {len(rows)} model(s)")
    return rows


def main() -> None:
    write_comparison()


if __name__ == "__main__":
    main()
