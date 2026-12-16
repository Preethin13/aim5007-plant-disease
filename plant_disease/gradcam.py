# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Grad-CAM heatmaps for a chosen convolutional layer.

The map is the ReLU of a weighted sum of the layer's feature maps. Weights are
the spatial average of the gradients of the predicted class. Bright regions are
the pixels that most increased that class score.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()

    def _save_activation(self, _module, _inputs, output) -> None:
        # Clone because EfficientNet's last SiLU is inplace and would otherwise
        # overwrite the map Grad-CAM needs.
        self.activations = output.detach().clone()

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach().clone()

    def __call__(self, images: torch.Tensor, class_index: int | None = None):
        """Compute a Grad-CAM map for one image batch of shape NCHW.

        Passing a class index explains that class. The default explains the
        class the model actually predicted.
        """
        self.model.zero_grad(set_to_none=True)
        logits = self.model(images)
        if class_index is None:
            class_index = int(logits.argmax(dim=1)[0].item())
        score = logits[:, class_index].sum()
        score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture the target layer.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam[:, 0]
        flat = cam.flatten(1)
        cam_min = flat.min(dim=1).values[:, None, None]
        cam_max = flat.max(dim=1).values[:, None, None]
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam.detach().cpu().numpy(), class_index, logits.detach()


def denormalize(image: torch.Tensor, mean, std) -> np.ndarray:
    """CHW tensor to an RGB float image in [0, 1]."""
    array = image.detach().cpu().numpy().transpose(1, 2, 0)
    array = array * np.array(std) + np.array(mean)
    return np.clip(array, 0.0, 1.0)


def leaf_mask_from_border(rgb: np.ndarray, threshold: float = 28.0) -> np.ndarray:
    """Pixels that differ from the backdrop color estimated at the image border.

    PlantVillage leaves were photographed on a plain background, so the border
    is a reasonable estimate of that backdrop. This is a lab-image check, not
    a substitute for a field-photo test.
    """
    image = (rgb * 255.0).astype(np.float32)
    border = np.concatenate(
        [image[0, :, :], image[-1, :, :], image[:, 0, :], image[:, -1, :]],
        axis=0,
    )
    background = np.median(border, axis=0)
    distance = np.linalg.norm(image - background, axis=-1)
    return distance > threshold


def attention_on_leaf(cam: np.ndarray, rgb: np.ndarray) -> float:
    """Share of Grad-CAM mass that falls off the plain background."""
    mask = leaf_mask_from_border(rgb)
    total = float(cam.sum()) + 1e-8
    return float((cam * mask).sum() / total)
