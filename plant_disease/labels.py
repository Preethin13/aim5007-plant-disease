# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Class names and the leaf-id rule used to keep photos of one leaf together."""

from __future__ import annotations

# Canonical PlantVillage order (38 classes). Indices stay fixed so results
# can be compared with the published dataset.
CLASS_NAMES: list[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

DISPLAY_NAMES = {
    "baseline": "CNN from scratch",
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
}

MODEL_COLORS = {
    "baseline": "#6b7280",
    "resnet50": "#2563eb",
    "efficientnet_b0": "#059669",
}


def pretty_class(name: str) -> str:
    """Turn a folder name into a label that reads well on a slide."""
    crop, _, disease = name.partition("___")
    crop = (
        crop.replace("_", " ")
        .replace("(including sour)", "")
        .replace("(maize)", "")
        .replace(" ,", ",")
        .strip(" ,")
    )
    crop = " ".join(crop.split())
    disease = " ".join(disease.replace("_", " ").split())
    if disease.lower() == "healthy":
        return f"{crop} (healthy)"
    return f"{crop} — {disease}"


def leaf_lookup_key(file_name: str) -> str:
    """Match the PlantVillage leaf map key for one image file name.

    Several photos can belong to the same physical leaf. The official split
    uses that grouping so those photos are not scattered across train and test.
    """
    identifier = file_name.replace("_final_masked", "")
    if "___" in identifier:
        identifier = identifier.split("___")[-1]
    identifier = identifier.split("copy")[0]
    for suffix in (".jpg", ".JPG", ".png", ".PNG", ".jpeg", ".JPEG"):
        identifier = identifier.replace(suffix, "")
    return identifier.strip().lower()
