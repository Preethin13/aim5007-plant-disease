# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Local demo site for the plant-disease project.

Open http://127.0.0.1:8765 after starting this file. Prediction uses the CPU
so a training job can keep the GPU.
"""

from __future__ import annotations

import base64
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import numpy as np
import torch
from PIL import Image

from plant_disease.config import DATA_DIR, OUTPUT_DIR
from plant_disease.data import load_splits
from plant_disease.labels import pretty_class
from plant_disease.plantdoc import PLANTDOC_TO_CLASS
from plant_disease.predict import load_checkpoint, score_leaf

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "demo"
DEVICE = torch.device("cpu")
HOST = "127.0.0.1"
PORT = 8765
MODELS = ("efficientnet_b0", "resnet50", "baseline")

torch.set_num_threads(2)
_loaded: dict = {}
_examples: dict[str, dict] = {}


def _png(rgb: np.ndarray) -> str:
    image = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _jpeg_bytes(path: Path) -> bytes:
    image = Image.open(path).convert("RGB")
    image.thumbnail((480, 480))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=82)
    return buffer.getvalue()


def prepare_examples() -> None:
    splits = load_splits()
    laboratory = [
        "Tomato___Late_blight",
        "Tomato___healthy",
        "Apple___Apple_scab",
        "Corn_(maize)___Common_rust_",
        "Grape___Black_rot",
        "Potato___Early_blight",
    ]
    for name in laboratory:
        record = next(row for row in splits["test"] if row["class_name"] == name)
        example_id = f"lab-{len(_examples)}"
        image_path = Path(record["path"])
        _examples[example_id] = {
            "id": example_id,
            "group": "laboratory",
            "label": pretty_class(name),
            "path": str(image_path),
            "thumb_bytes": _jpeg_bytes(image_path),
        }
    field_files = [
        ("Tomato leaf late blight", "IMG_5808.jpg"),
        ("Corn rust leaf", "1355.50commonrust.jpg"),
        ("Apple Scab Leaf", "apples_apple-scab_01_zoom.jpg"),
        ("grape leaf black rot", "grape_F15a.jpg"),
    ]
    field_root = DATA_DIR / "plantdoc" / "test"
    for folder, file_name in field_files:
        image = field_root / folder / file_name
        if not image.is_file():
            continue
        example_id = f"field-{len(_examples)}"
        _examples[example_id] = {
            "id": example_id,
            "group": "field",
            "label": pretty_class(PLANTDOC_TO_CLASS[folder]),
            "path": str(image),
            "thumb_bytes": _jpeg_bytes(image),
        }


def model_for(name: str):
    if name not in MODELS:
        raise ValueError(name)
    if _loaded.get("name") != name:
        model, checkpoint = load_checkpoint(name, DEVICE)
        _loaded.clear()
        _loaded["name"] = name
        _loaded["model"] = model
        _loaded["checkpoint"] = checkpoint
    return _loaded["model"], _loaded["checkpoint"]


def overview() -> dict:
    rows = []
    field_images = None
    for name in MODELS:
        laboratory = json.loads((OUTPUT_DIR / name / "test_metrics.json").read_text())
        field = json.loads((OUTPUT_DIR / "plantdoc" / f"{name}.json").read_text())
        field_images = field["images"]
        rows.append(
            {
                "model": laboratory["display_name"],
                "laboratory_accuracy": laboratory["test_accuracy"],
                "laboratory_f1": laboratory["test_macro_f1"],
                "field_accuracy": field["accuracy"],
                "field_f1": field["macro_f1"],
            }
        )
    return {"laboratory_images": 10938, "field_images": field_images, "models": rows}


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def official_results() -> dict:
    summary = _read_json(OUTPUT_DIR / "final" / "summary.json")
    attention = _read_json(OUTPUT_DIR / "gradcam" / "attention.json") or {}
    if summary is None:
        raise FileNotFoundError("outputs/final/summary.json")
    models = []
    for name in MODELS:
        block = summary["main"][name]
        laboratory = _read_json(OUTPUT_DIR / name / "test_metrics.json") or {}
        field = block["plantdoc"]
        models.append(
            {
                "id": name,
                "model": block["label"],
                "parameters": laboratory.get("parameters"),
                "laboratory_accuracy": block["accuracy"],
                "laboratory_f1": block["macro_f1"],
                "field_accuracy": field["accuracy"],
                "field_f1": field["macro_f1"],
                "field_images": field["images"],
            }
        )
    return {
        "seeds": summary["seeds"],
        "laboratory_images": 10938,
        "classes": 38,
        "target_accuracy": 0.98,
        "attention": {
            "images": attention.get("images"),
            "mean": attention.get("mean_leaf_attention"),
            "correct": attention.get("mean_leaf_attention_correct"),
            "incorrect": attention.get("mean_leaf_attention_incorrect"),
        },
        "models": models,
        "ablations": [
            {
                "label": row["label"],
                "accuracy": row["accuracy"],
                "macro_f1": row["macro_f1"],
            }
            for row in summary["ablations"]
        ],
        "strong_field": summary["plantdoc"]["strong"],
    }


def predict_path(path: str, model_name: str, true_label: str | None) -> dict:
    model, checkpoint = model_for(model_name)
    scored = score_leaf(model, checkpoint, DEVICE, Image.open(path), model_name)
    predicted = scored["ranking"][0]["class"]
    return {
        "model": scored["model"],
        "ranking": scored["ranking"],
        "leaf_attention": scored["leaf_attention"],
        "input": _png(scored["input_rgb"]),
        "overlay": _png(scored["overlay_rgb"]),
        "true_label": true_label,
        "correct": None if true_label is None else predicted == true_label,
        "source": "upload",
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        print(f"{self.address_string()} {format % args}", flush=True)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/overview":
            self._json(200, overview())
            return
        if path == "/api/results":
            self._json(200, official_results())
            return
        if path.startswith("/figures/"):
            figures = {
                "comparison.png": OUTPUT_DIR / "final" / "main_accuracy.png",
                "training.png": OUTPUT_DIR / "training_curves.png",
                "ablations.png": OUTPUT_DIR / "final" / "ablations.png",
                "plantdoc.png": OUTPUT_DIR / "final" / "plantdoc.png",
            }
            figure = figures.get(path.removeprefix("/figures/"))
            if figure is None or not figure.is_file():
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            self._send(200, figure.read_bytes(), "image/png")
            return
        if path == "/api/examples":
            public = [
                {
                    "id": value["id"],
                    "group": value["group"],
                    "label": value["label"],
                    "thumb": f"/media/{value['id']}",
                }
                for value in _examples.values()
            ]
            self._json(200, {"examples": public})
            return
        if path.startswith("/media/"):
            example = _examples.get(path.removeprefix("/media/"))
            if example is None:
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            self._send(200, example["thumb_bytes"], "image/jpeg")
            return
        if path == "/":
            path = "/index.html"
        file_path = (DEMO_DIR / path.lstrip("/")).resolve()
        if not str(file_path).startswith(str(DEMO_DIR.resolve())) or not file_path.is_file():
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        kind = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
        }.get(file_path.suffix, "application/octet-stream")
        self._send(200, file_path.read_bytes(), kind)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/predict":
            self._json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length > 8_000_000:
            self._json(413, {"error": "Image is larger than 8 MB."})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            model_name = payload.get("model", "efficientnet_b0")
            if model_name not in MODELS:
                raise ValueError("Unknown model")
            if payload.get("example_id"):
                example = _examples[payload["example_id"]]
                result = predict_path(example["path"], model_name, example["label"])
                result["source"] = example["group"]
            else:
                encoded = payload.get("image", "")
                if "," in encoded:
                    encoded = encoded.split(",", 1)[1]
                image = Image.open(BytesIO(base64.b64decode(encoded)))
                image.load()
                model, checkpoint = model_for(model_name)
                scored = score_leaf(model, checkpoint, DEVICE, image, model_name)
                result = {
                    "model": scored["model"],
                    "ranking": scored["ranking"],
                    "leaf_attention": scored["leaf_attention"],
                    "input": _png(scored["input_rgb"]),
                    "overlay": _png(scored["overlay_rgb"]),
                    "true_label": None,
                    "correct": None,
                }
            self._json(200, result)
        except Exception as exc:
            self._json(400, {"error": str(exc)})


def main() -> None:
    prepare_examples()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Demo ready at http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
