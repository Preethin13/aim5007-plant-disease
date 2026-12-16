# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Baseline CNN and the two ImageNet models from the proposal."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet50,
)


class BaselineCNN(nn.Module):
    """Four convolutional blocks trained from scratch.

    Each block is conv 3x3, batch norm, ReLU, and 2x2 max-pooling.
    Channel widths are 32, 64, 128, 256. Global average pooling keeps the
    classifier small and makes the last map a natural Grad-CAM target.
    """

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        channels = (32, 64, 128, 256)
        layers: list[nn.Module] = []
        in_channels = 3
        for width in channels:
            layers.extend(
                [
                    nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=False),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = width
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch_flatten(x)
        x = self.dropout(x)
        return self.fc(x)


def torch_flatten(x):
    return x.flatten(1)


def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    if model_name == "baseline":
        return BaselineCNN(num_classes=num_classes, dropout=dropout)

    if model_name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if model_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Unknown model {model_name}")


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    parameters = model.parameters()
    if trainable_only:
        parameters = (p for p in parameters if p.requires_grad)
    return sum(p.numel() for p in parameters)


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """Train only the new classifier. The ImageNet trunk stays fixed."""
    if model_name == "baseline":
        return
    for parameter in model.parameters():
        parameter.requires_grad = False
    head = model.fc if model_name == "resnet50" else model.classifier
    for parameter in head.parameters():
        parameter.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True


def unfreeze_last_stage(model: nn.Module, model_name: str) -> None:
    """Train the classifier and the last convolutional stage only."""
    freeze_backbone(model, model_name)
    if model_name == "resnet50":
        stages = [model.layer4]
    elif model_name == "efficientnet_b0":
        # The last MBConv stage and the final convolution.
        stages = [model.features[-2], model.features[-1]]
    else:
        raise ValueError(model_name)
    for stage in stages:
        for parameter in stage.parameters():
            parameter.requires_grad = True


def gradcam_target(model: nn.Module, model_name: str) -> nn.Module:
    if model_name == "baseline":
        # Last ReLU in the fourth block: features is conv, bn, relu, pool, repeated.
        return model.features[14]
    if model_name == "resnet50":
        return model.layer4[-1]
    if model_name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(model_name)
