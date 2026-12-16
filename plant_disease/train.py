# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Train the baseline CNN, ResNet-50, and EfficientNet-B0.

Transfer models follow the proposal: train a new classifier on a frozen
ImageNet trunk, then fine-tune the whole network at a lower learning rate.
AdamW, cosine decay, dropout, and a class-weighted loss are used throughout.
Early stopping watches validation macro-F1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from plant_disease.config import OUTPUT_DIR, get_device, set_seed
from plant_disease.data import class_weights_from_records, load_splits, make_loaders
from plant_disease.engine import collect_predictions, evaluate, train_one_epoch
from plant_disease.labels import CLASS_NAMES, DISPLAY_NAMES, pretty_class
from plant_disease.metrics import classification_scores
from plant_disease.models import (
    build_model,
    count_parameters,
    freeze_backbone,
    unfreeze_all,
    unfreeze_last_stage,
)
from plant_disease.plots import confusion_heatmap, set_style, top_confusions


def _log(path: Path, message: str) -> None:
    print(message, flush=True)
    with path.open("a") as handle:
        handle.write(message + "\n")


def _epoch_row(phase: str, epoch: int, train_stats, val_stats, lr: float) -> dict:
    return {
        "phase": phase,
        "epoch": epoch,
        "lr": lr,
        "train_loss": train_stats.loss,
        "train_accuracy": train_stats.accuracy,
        "train_macro_f1": train_stats.macro_f1,
        "val_loss": val_stats.loss,
        "val_accuracy": val_stats.accuracy,
        "val_macro_f1": val_stats.macro_f1,
        "seconds": train_stats.seconds + val_stats.seconds,
        "images_per_second": train_stats.images / max(train_stats.seconds, 1e-6),
    }


def _fit_phase(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    num_classes,
    epochs: int,
    patience: int,
    phase: str,
    run_dir: Path,
    history: list[dict],
    best: dict,
    limit_batches: int | None,
) -> None:
    log_path = run_dir / "train.log"
    stale = 0
    for epoch in range(1, epochs + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            num_classes,
            limit_batches,
            desc=f"{phase} train {epoch}",
        )
        val_stats, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
            num_classes,
            limit_batches,
            desc=f"{phase} val {epoch}",
        )
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        row = _epoch_row(phase, epoch, train_stats, val_stats, lr)
        history.append(row)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        _log(
            log_path,
            (
                f"{phase} epoch {epoch}/{epochs}  "
                f"train loss {train_stats.loss:.4f} acc {train_stats.accuracy:.3f}  "
                f"val loss {val_stats.loss:.4f} acc {val_stats.accuracy:.3f} "
                f"macroF1 {val_stats.macro_f1:.3f}  "
                f"{train_stats.images / max(train_stats.seconds, 1e-6):.0f} img/s"
            ),
        )
        if val_stats.macro_f1 > best["val_macro_f1"]:
            best["val_macro_f1"] = val_stats.macro_f1
            best["phase"] = phase
            best["epoch"] = epoch
            torch.save(best["checkpoint_fn"](model), run_dir / "best.pt")
            stale = 0
            _log(log_path, f"  saved best checkpoint (val macro-F1 {val_stats.macro_f1:.4f})")
        else:
            stale += 1
            if stale >= patience:
                _log(log_path, f"  early stop: validation macro-F1 did not improve for {patience} epochs")
                break


def train_one(args, model_name: str) -> Path | None:
    device = get_device()
    set_seed(args.seed)
    splits = load_splits()
    num_classes = len(splits["class_names"])
    run_dir = OUTPUT_DIR / (args.run_name or model_name)
    if (run_dir / "test_metrics.json").exists() and not args.force:
        print(f"skipping {model_name}: {run_dir / 'test_metrics.json'} already exists")
        return run_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    if log_path.exists() and args.force:
        log_path.unlink()

    train_loader, val_loader, test_loader, train_records, _, test_records = make_loaders(
        splits,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        augment=not args.no_augment,
        max_per_class=args.max_per_class,
        max_train_per_class=args.max_train_per_class,
        strong_augment=args.strong_augment,
    )
    pretrained = model_name != "baseline" and not args.from_scratch
    model = build_model(model_name, num_classes, pretrained=pretrained, dropout=args.dropout)
    model.to(device)

    use_weights = not args.no_class_weights
    weights = class_weights_from_records(train_records, num_classes)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, device=device) if use_weights else None
    )

    _log(log_path, f"device {device}  model {DISPLAY_NAMES[model_name]}")
    _log(
        log_path,
        (
            f"train {len(train_records)}  val batches will use the held-out leaves  "
            f"test {len(test_records)}  pretrained {pretrained}  "
            f"class weights {use_weights}  augment {not args.no_augment}  "
            f"strong augment {args.strong_augment}  freeze {args.freeze_depth}  "
            f"max train per class {args.max_train_per_class}"
        ),
    )
    _log(
        log_path,
        f"parameters {count_parameters(model):,}  "
        f"class-weight range {weights.min():.2f}–{weights.max():.2f}",
    )

    history: list[dict] = []
    best = {"val_macro_f1": -1.0, "phase": None, "epoch": None}

    def checkpoint_fn(current):
        return {
            "model_name": model_name,
            "state_dict": current.state_dict(),
            "class_names": splits["class_names"],
            "image_size": args.image_size,
            "dropout": args.dropout,
            "pretrained": pretrained,
            "seed": args.seed,
        }

    best["checkpoint_fn"] = checkpoint_fn

    def make_optimizer(lr: float):
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)

    full_run = args.limit_batches is None and args.max_per_class is None
    if model_name == "baseline" or not pretrained:
        epochs = args.baseline_epochs
        optimizer = make_optimizer(args.baseline_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=args.baseline_lr / 50
        )
        _log(log_path, f"trainable parameters {count_parameters(model, trainable_only=True):,}")
        _fit_phase(
            model,
            train_loader,
            val_loader,
            criterion,
            optimizer,
            scheduler,
            device,
            num_classes,
            epochs,
            args.baseline_patience,
            "baseline" if model_name == "baseline" else "scratch",
            run_dir,
            history,
            best,
            args.limit_batches,
        )
    else:
        freeze_backbone(model, model_name)
        _log(
            log_path,
            f"head phase trainable parameters {count_parameters(model, trainable_only=True):,}",
        )
        optimizer = make_optimizer(args.head_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.head_epochs, 1), eta_min=args.head_lr / 50
        )
        _fit_phase(
            model,
            train_loader,
            val_loader,
            criterion,
            optimizer,
            scheduler,
            device,
            num_classes,
            args.head_epochs,
            patience=args.head_epochs + 1,
            phase="head",
            run_dir=run_dir,
            history=history,
            best=best,
            limit_batches=args.limit_batches,
        )
        head_checkpoint = run_dir / "best.pt"
        if head_checkpoint.exists():
            saved = torch.load(head_checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(saved["state_dict"])
            _log(log_path, "loaded the best head checkpoint before the second phase")
        if args.freeze_depth == "full":
            unfreeze_all(model)
            second_phase = "finetune"
        elif args.freeze_depth == "last":
            unfreeze_last_stage(model, model_name)
            second_phase = "last"
        elif args.freeze_depth == "head":
            freeze_backbone(model, model_name)
            second_phase = "head"
        else:
            raise ValueError(args.freeze_depth)
        _log(
            log_path,
            f"{second_phase} trainable parameters {count_parameters(model, trainable_only=True):,}",
        )
        optimizer = make_optimizer(args.finetune_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.finetune_epochs, 1), eta_min=args.finetune_lr / 50
        )
        _fit_phase(
            model,
            train_loader,
            val_loader,
            criterion,
            optimizer,
            scheduler,
            device,
            num_classes,
            args.finetune_epochs,
            args.patience,
            second_phase,
            run_dir,
            history,
            best,
            args.limit_batches,
        )

    best_path = run_dir / "best.pt"
    if not best_path.exists():
        _log(log_path, "no checkpoint was saved")
        return None

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    y_true, y_pred, confidence = collect_predictions(
        model, test_loader, device, limit_batches=args.limit_batches
    )
    names = [pretty_class(name) for name in CLASS_NAMES]
    report, cm = classification_scores(y_true, y_pred, names)
    test_metrics = {
        "model": model_name,
        "display_name": DISPLAY_NAMES[model_name],
        "test_accuracy": float((y_true == y_pred).mean()),
        "test_macro_f1": float(report["macro avg"]["f1-score"]),
        "test_weighted_f1": float(report["weighted avg"]["f1-score"]),
        "parameters": count_parameters(model),
        "best_val_macro_f1": best["val_macro_f1"],
        "best_phase": best["phase"],
        "best_epoch": best["epoch"],
        "seed": args.seed,
        "pretrained": pretrained,
        "class_weighted_loss": use_weights,
        "augmentation": not args.no_augment,
        "strong_augmentation": args.strong_augment,
        "freeze_depth": args.freeze_depth if pretrained else "scratch",
        "max_train_per_class": args.max_train_per_class,
        "train_images": len(train_records),
        "full_data": full_run,
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    (run_dir / "classification_report.json").write_text(json.dumps(report, indent=2))
    np.save(run_dir / "confusion.npy", cm)
    np.savez_compressed(
        run_dir / "predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        confidence=confidence,
    )
    if full_run:
        set_style()
        confusion_heatmap(cm, run_dir / "confusion_matrix.png")
        pairs = top_confusions(cm, CLASS_NAMES, run_dir / "confusions.png")
        (run_dir / "top_confusions.json").write_text(json.dumps(pairs, indent=2))
        (run_dir / "done.json").write_text(json.dumps(test_metrics, indent=2))
    _log(
        log_path,
        (
            f"TEST accuracy {test_metrics['test_accuracy']:.4f}  "
            f"macro-F1 {test_metrics['test_macro_f1']:.4f}  "
            f"(checkpoint chosen by validation macro-F1, test scored once)"
        ),
    )
    if device.type == "mps":
        torch.mps.empty_cache()
    return run_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Train plant-disease models")
    parser.add_argument(
        "--model",
        default="all",
        choices=["baseline", "resnet50", "efficientnet_b0", "all"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--baseline-epochs", type=int, default=6)
    parser.add_argument("--baseline-lr", type=float, default=1e-3)
    parser.add_argument("--baseline-patience", type=int, default=4)
    parser.add_argument("--head-epochs", type=int, default=1)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--max-train-per-class", type=int, default=None)
    parser.add_argument("--limit-batches", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--strong-augment", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument(
        "--freeze-depth",
        default="full",
        choices=["head", "last", "full"],
        help="After the frozen-head epoch, train the classifier, the last stage, or the full network.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_augment and args.strong_augment:
        raise SystemExit("Choose either --no-augment or --strong-augment")
    if args.model == "all" and args.run_name:
        raise SystemExit("--run-name is only used with a single --model")
    models = ["baseline", "resnet50", "efficientnet_b0"] if args.model == "all" else [args.model]
    # Train the compact pretrained model first so a partial run still has the
    # main midterm result. The from-scratch CNN is the comparison, not the
    # model we would ship.
    if args.model == "all":
        models = ["efficientnet_b0", "resnet50", "baseline"]
    saved_batch = args.batch_size
    for model_name in models:
        # The small CNN is overhead-bound on Apple GPU, so a larger batch
        # is faster and still fits. Pretrained models stay at the requested size.
        if model_name == "baseline" and saved_batch == 32:
            args.batch_size = 64
        else:
            args.batch_size = saved_batch
        train_one(args, model_name)
    from plant_disease.report import write_comparison

    write_comparison()


if __name__ == "__main__":
    main()
