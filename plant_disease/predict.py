# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Score one leaf and save a Grad-CAM figure. Useful as a live demo."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import torch
from PIL import Image

from plant_disease.config import IMAGENET_MEAN, IMAGENET_STD, OUTPUT_DIR, get_device
from plant_disease.data import build_transforms, load_splits
from plant_disease.gradcam import GradCAM, attention_on_leaf, denormalize
from plant_disease.labels import DISPLAY_NAMES, pretty_class
from plant_disease.models import build_model, gradcam_target
from plant_disease.plots import save, set_style


def load_checkpoint(model_name: str, device: torch.device):
    """Load a saved model onto the given device. The demo uses CPU on purpose."""
    checkpoint = torch.load(
        OUTPUT_DIR / model_name / "best.pt", map_location=device, weights_only=False
    )
    model = build_model(
        model_name,
        num_classes=len(checkpoint["class_names"]),
        pretrained=False,
        dropout=checkpoint.get("dropout", 0.3),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def _load(model_name: str):
    device = get_device()
    model, checkpoint = load_checkpoint(model_name, device)
    return model, checkpoint, device


def score_leaf(model, checkpoint, device: torch.device, image: Image.Image, model_name: str) -> dict:
    """Classify one PIL image and build the Grad-CAM overlay the model actually saw."""
    class_names = checkpoint["class_names"]
    transform = build_transforms(checkpoint.get("image_size", 224), train=False, augment=False)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    extractor = GradCAM(model, gradcam_target(model, model_name))
    cam, pred_index, logits = extractor(tensor)
    extractor.close()
    probabilities = torch.softmax(logits, dim=1)[0].detach().cpu()
    top = torch.topk(probabilities, k=3)
    rgb = denormalize(tensor[0], IMAGENET_MEAN, IMAGENET_STD)
    cam = cam[0]
    score = attention_on_leaf(cam, rgb)
    heatmap = plt.cm.jet(cam)[..., :3]
    overlay = (0.55 * rgb + 0.45 * heatmap).clip(0, 1)
    ranking = [
        {
            "class": pretty_class(class_names[int(index)]),
            "probability": float(probabilities[int(index)]),
        }
        for index in top.indices
    ]
    return {
        "model": DISPLAY_NAMES[model_name],
        "ranking": ranking,
        "leaf_attention": score,
        "input_rgb": rgb,
        "heatmap_rgb": heatmap,
        "overlay_rgb": overlay,
        "predicted_index": pred_index,
        "class_names": class_names,
    }


def predict_image(image_path: str, model_name: str = "efficientnet_b0") -> dict:
    set_style()
    model, checkpoint, device = _load(model_name)
    image = Image.open(image_path)
    scored = score_leaf(model, checkpoint, device, image, model_name)
    rgb = scored["input_rgb"]
    ranking = scored["ranking"]
    score = scored["leaf_attention"]
    pred_name = ranking[0]["class"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    axes[0].imshow(rgb)
    axes[0].set_title("Input")
    axes[1].imshow(scored["heatmap_rgb"])
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(scored["overlay_rgb"])
    axes[2].set_title(f"{pred_name}\n{ranking[0]['probability']:.0%}")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(DISPLAY_NAMES[model_name], fontsize=14)
    out = OUTPUT_DIR / "demo_prediction.png"
    save(fig, out)

    print(f"image: {image_path}")
    for rank, item in enumerate(ranking, start=1):
        print(f"  {rank}. {item['class']}  {item['probability']:.1%}")
    print(f"leaf attention: {score:.0%}")
    print(f"saved {out}")
    return {"ranking": ranking, "leaf_attention": score, "figure": str(out)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one leaf image")
    parser.add_argument("--image", default=None)
    parser.add_argument("--model", default="efficientnet_b0")
    parser.add_argument(
        "--example",
        action="store_true",
        help="Use a tomato late-blight photo from the test split",
    )
    args = parser.parse_args()
    image = args.image
    if args.example or image is None:
        splits = load_splits()
        image = next(
            record["path"]
            for record in splits["test"]
            if record["class_name"] == "Tomato___Late_blight"
        )
    predict_image(image, args.model)


if __name__ == "__main__":
    main()
