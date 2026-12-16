# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Image lists, leaf-grouped splits, and dataloaders.

The published PlantVillage color split already keeps photos of the same leaf
on one side of the train/test cut. This module holds out 10% of the training
leaves for validation, so model selection never sees the test set and never
sees a second photo of a training leaf.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from plant_disease.config import IMAGENET_MEAN, IMAGENET_STD, SPLITS_PATH
from plant_disease.labels import CLASS_NAMES, CLASS_TO_INDEX, leaf_lookup_key

ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_leaf_map(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def leaf_id_for(file_name: str, class_name: str, leaf_map: dict) -> str:
    key = leaf_lookup_key(file_name)
    suggestions = leaf_map.get(key)
    if not suggestions:
        return f"fallback_{key}"
    if len(suggestions) == 1:
        return suggestions[0]
    for suggestion in suggestions:
        if class_name in suggestion:
            return suggestion
    return f"fallback_{key}"


def records_from_split_file(split_file: Path, image_root: Path, leaf_map: dict) -> list[dict]:
    records = []
    missing = 0
    for line in split_file.read_text().splitlines():
        rel = line.strip()
        if not rel:
            continue
        parts = rel.split("/")
        # raw/color/<class>/<file>
        if len(parts) < 4:
            continue
        class_name = parts[2]
        if class_name not in CLASS_TO_INDEX:
            raise KeyError(f"Unexpected class folder: {class_name}")
        path = image_root / rel
        if not path.exists():
            missing += 1
            continue
        crop, _, disease = class_name.partition("___")
        records.append(
            {
                "path": str(path),
                "class_name": class_name,
                "label": CLASS_TO_INDEX[class_name],
                "leaf_id": leaf_id_for(parts[-1], class_name, leaf_map),
                "crop": crop,
                "disease": disease,
            }
        )
    if missing:
        raise FileNotFoundError(
            f"{missing} images listed in {split_file.name} are not under {image_root}. "
            "Run python -m plant_disease.download first."
        )
    return records


def leaf_grouped_splits(
    records: list[dict],
    test_fraction: float = 0.2,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split by leaf, then by class.

    Photos whose file names are copies of the same leaf stay in one split.
    The published train/test lists still separate a few of those copies, so
    the split is rebuilt from the leaf id instead of reused as-is.
    """
    rng = random.Random(seed)
    by_class: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_class[record["label"]].append(record)

    train_out: list[dict] = []
    val_out: list[dict] = []
    test_out: list[dict] = []
    for recs in by_class.values():
        groups: dict[str, list[dict]] = defaultdict(list)
        for record in recs:
            groups[record["leaf_id"]].append(record)
        leaves = list(groups.items())
        rng.shuffle(leaves)
        test_target = max(1, int(round(test_fraction * len(recs))))
        val_target = max(1, int(round(val_fraction * len(recs))))
        test_ids: set[str] = set()
        val_ids: set[str] = set()
        test_n = 0
        val_n = 0
        for index, (leaf_id, members) in enumerate(leaves):
            # Leave at least one leaf in training.
            if index >= len(leaves) - 1 and (test_ids or val_ids):
                break
            if test_n < test_target:
                test_ids.add(leaf_id)
                test_n += len(members)
            elif val_n < val_target:
                val_ids.add(leaf_id)
                val_n += len(members)
        for leaf_id, members in leaves:
            if leaf_id in test_ids:
                test_out.extend(members)
            elif leaf_id in val_ids:
                val_out.extend(members)
            else:
                train_out.extend(members)
    return train_out, val_out, test_out


def write_splits(
    train_records: list[dict],
    val_records: list[dict],
    test_records: list[dict],
    path: Path = SPLITS_PATH,
) -> None:
    payload = {
        "class_names": CLASS_NAMES,
        "train": train_records,
        "val": val_records,
        "test": test_records,
        "note": (
            "Train, validation, and test are leaf-grouped (about 70/10/20). "
            "Copy shots of the same leaf cannot fall into more than one split."
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def load_splits(path: Path = SPLITS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run python -m plant_disease.download first."
        )
    return json.loads(path.read_text())


def _limit_per_class(records: list[dict], max_per_class: int | None, seed: int) -> list[dict]:
    if not max_per_class:
        return records
    rng = random.Random(seed)
    buckets: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        buckets[record["label"]].append(record)
    kept: list[dict] = []
    for label in sorted(buckets):
        group = buckets[label][:]
        rng.shuffle(group)
        kept.extend(group[:max_per_class])
    return kept


def _worker_init(worker_id: int) -> None:
    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class LeafImageDataset(Dataset):
    def __init__(self, records: list[dict], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record["path"]).convert("RGB")
        return self.transform(image), record["label"]


def build_transforms(image_size: int, train: bool, augment: bool, strong: bool = False):
    if train and augment and strong:
        # Wider crop, rotation, and color shift, plus random erasing.
        # This is the field-robustness variant, not the default recipe.
        return T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(40),
                T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.08),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                T.RandomErasing(p=0.25),
            ]
        )
    if train and augment:
        return T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(20),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    resize = int(round(image_size * 256 / 224))
    return T.Compose(
        [
            T.Resize(resize),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def class_weights_from_records(records: list[dict], num_classes: int) -> np.ndarray:
    """Balanced weights: total / (present classes * class count)."""
    labels = [record["label"] for record in records]
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float32)
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return weights


def make_loaders(
    splits: dict,
    image_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    augment: bool = True,
    max_per_class: int | None = None,
    max_train_per_class: int | None = None,
    strong_augment: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader, list[dict], list[dict], list[dict]]:
    # A training-size ablation keeps the same validation and test leaves.
    # The reduced training subset is fixed (seed 42) so later seeds change
    # optimization only, not which images are kept.
    if max_train_per_class is not None:
        train_records = _limit_per_class(splits["train"], max_train_per_class, 42)
        val_records = list(splits["val"])
        test_records = list(splits["test"])
    else:
        train_records = _limit_per_class(splits["train"], max_per_class, seed)
        val_records = _limit_per_class(splits["val"], max_per_class, seed + 1)
        test_records = _limit_per_class(splits["test"], max_per_class, seed + 2)

    train_ds = LeafImageDataset(
        train_records, build_transforms(image_size, True, augment, strong=strong_augment)
    )
    eval_tf = build_transforms(image_size, False, False)
    val_ds = LeafImageDataset(val_records, eval_tf)
    test_ds = LeafImageDataset(test_records, eval_tf)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": False,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
        loader_kwargs["worker_init_fn"] = _worker_init

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader, train_records, val_records, test_records
