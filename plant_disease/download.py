# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Download the PlantVillage color images and write a leakage-safe split.

Source: the Hugging Face mirror of the Mohanty et al. PlantVillage release
(https://huggingface.co/datasets/mohanty/PlantVillage). The zip is about 2.2 GB
because it also contains grayscale and segmented copies. Only the color photos
listed in the official train and test manifests are extracted.
"""

from __future__ import annotations

import json
import subprocess
import zipfile
from collections import Counter
from pathlib import Path


from plant_disease.config import DATA_DIR, IMAGE_ROOT, META_DIR, SPLITS_PATH
from plant_disease.data import (
    leaf_grouped_splits,
    load_leaf_map,
    records_from_split_file,
    write_splits,
)
from plant_disease.labels import CLASS_NAMES, pretty_class

ZIP_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip"
TRAIN_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/color_train.txt"
TEST_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/color_test.txt"
LEAF_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/leaf_grouping/leaf-map.json"

ZIP_PATH = DATA_DIR / "data.zip"
TRAIN_LIST = META_DIR / "color_train.txt"
TEST_LIST = META_DIR / "color_test.txt"
LEAF_MAP_PATH = META_DIR / "leaf-map.json"
READY_MARK = IMAGE_ROOT / ".color_ready"


def _curl(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"already present: {dest}")
        return
    print(f"downloading {dest.name}")
    subprocess.run(
        ["curl", "-fL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(dest), url],
        check=True,
    )


def _zip_prefix(zip_path: Path, sample_rel: str) -> str:
    with zipfile.ZipFile(zip_path) as archive:
        matches = [name for name in archive.namelist() if name.endswith(sample_rel)]
    if not matches:
        raise FileNotFoundError(
            f"Could not find {sample_rel} inside {zip_path.name}. "
            "The archive layout is not the one this script expects."
        )
    prefix = matches[0][: -len(sample_rel)]
    print(f"archive prefix: {prefix!r}")
    return prefix


def _extract_color(zip_path: Path, prefix: str, manifest_paths: list[str]) -> None:
    """Extract only the color photos. Grayscale and segmented copies stay in the zip."""
    del manifest_paths  # the color folder is exactly the official image set
    IMAGE_ROOT.mkdir(parents=True, exist_ok=True)
    pattern = f"{prefix}raw/color/*"
    print(f"extracting {pattern}")
    subprocess.run(
        ["unzip", "-n", "-q", str(zip_path), pattern, "-d", str(IMAGE_ROOT)],
        check=True,
    )


def _summarize(records: list[dict]) -> dict:
    counts = Counter(record["class_name"] for record in records)
    leaves = len({(record["class_name"], record["leaf_id"]) for record in records})
    return {
        "images": len(records),
        "leaves": leaves,
        "min_class": min(counts.values()) if counts else 0,
        "max_class": max(counts.values()) if counts else 0,
        "per_class": {pretty_class(name): counts[name] for name in CLASS_NAMES},
    }


def prepare(seed: int = 42, keep_zip: bool = False) -> dict:
    META_DIR.mkdir(parents=True, exist_ok=True)
    _curl(TRAIN_URL, TRAIN_LIST)
    _curl(TEST_URL, TEST_LIST)
    _curl(LEAF_URL, LEAF_MAP_PATH)

    manifest_paths = [
        line.strip()
        for line in (TRAIN_LIST.read_text() + "\n" + TEST_LIST.read_text()).splitlines()
        if line.strip()
    ]
    sample = manifest_paths[0]
    if not READY_MARK.exists():
        _curl(ZIP_URL, ZIP_PATH)
        prefix = _zip_prefix(ZIP_PATH, sample)
        _extract_color(ZIP_PATH, prefix, manifest_paths)
        if prefix and not (IMAGE_ROOT / sample).exists():
            import shutil

            nested_root = IMAGE_ROOT / prefix.split("/")[0]
            for child in nested_root.iterdir():
                destination = IMAGE_ROOT / child.name
                if not destination.exists():
                    shutil.move(str(child), str(destination))
        missing = [rel for rel in manifest_paths if not (IMAGE_ROOT / rel).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images failed to extract. Example: {missing[0]}"
            )
        READY_MARK.write_text("ok\n")
        if not keep_zip and ZIP_PATH.exists():
            ZIP_PATH.unlink()
            print("removed data.zip after extraction")

    leaf_map = load_leaf_map(LEAF_MAP_PATH)
    all_records = records_from_split_file(TRAIN_LIST, IMAGE_ROOT, leaf_map)
    all_records += records_from_split_file(TEST_LIST, IMAGE_ROOT, leaf_map)
    train_records, val_records, test_records = leaf_grouped_splits(all_records, seed=seed)
    write_splits(train_records, val_records, test_records, SPLITS_PATH)

    summary = {
        "train": _summarize(train_records),
        "val": _summarize(val_records),
        "test": _summarize(test_records),
        "seed": seed,
    }
    summary_path = DATA_DIR / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(
        f"splits ready: train {summary['train']['images']}, "
        f"val {summary['val']['images']}, test {summary['test']['images']}"
    )
    return summary


def main() -> None:
    prepare()


if __name__ == "__main__":
    main()
