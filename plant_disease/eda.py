# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Save the dataset figures used in the midterm notebook."""

from __future__ import annotations

import json
from collections import Counter

from plant_disease.config import OUTPUT_DIR
from plant_disease.data import load_splits
from plant_disease.labels import CLASS_NAMES
from plant_disease.plots import class_balance, sample_grid, set_style


def run_eda() -> dict:
    set_style()
    splits = load_splits()
    all_records = splits["train"] + splits["val"] + splits["test"]
    figure_dir = OUTPUT_DIR / "eda"
    class_balance(all_records, CLASS_NAMES, figure_dir / "class_balance.png")
    sample_grid(all_records, CLASS_NAMES, figure_dir / "sample_grid.png")

    def pack(records: list[dict]) -> dict:
        counts = Counter(record["label"] for record in records)
        return {
            "images": len(records),
            "classes_present": len(counts),
            "leaves": len({(r["class_name"], r["leaf_id"]) for r in records}),
        }

    summary = {
        "num_classes": len(CLASS_NAMES),
        "train": pack(splits["train"]),
        "val": pack(splits["val"]),
        "test": pack(splits["test"]),
        "note": splits.get("note", ""),
    }
    figure_dir.mkdir(parents=True, exist_ok=True)
    (figure_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()
