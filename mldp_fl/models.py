"""Models that are compatible with per-sample gradients (no BatchNorm)."""
from __future__ import annotations

import types

import torch.nn as nn


def _residual_forward(self, x):
    """torchvision BasicBlock.forward without the in-place ``+=`` Opacus can't trace."""
    identity = x if self.downsample is None else self.downsample(x)
    out = self.relu(self.bn1(self.conv1(x)))
    out = self.bn2(self.conv2(out))
    return self.relu(out + identity)


class SmallCNN(nn.Module):
    """Three conv blocks with GroupNorm, global pooling and a linear head."""

    def __init__(self, num_classes: int, width: int = 32):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.GroupNorm(8, cout),
                nn.ReLU(inplace=False),
            )

        self.features = nn.Sequential(
            block(3, width), nn.MaxPool2d(2),
            block(width, 2 * width), nn.MaxPool2d(2),
            block(2 * width, 4 * width), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(4 * width, num_classes)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def build_model(arch: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if arch == "cnn":
        return SmallCNN(num_classes)
    if arch == "resnet18":
        from opacus.validators import ModuleValidator
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        # DP-SGD needs per-sample gradients, which BatchNorm breaks: swap in GroupNorm.
        model = ModuleValidator.fix(model)
        from torchvision.models.resnet import BasicBlock

        for module in model.modules():  # Opacus hooks cannot follow in-place operations
            if isinstance(module, nn.ReLU):
                module.inplace = False
            if isinstance(module, BasicBlock):
                module.forward = types.MethodType(_residual_forward, module)
        return model
    raise ValueError(f"Unknown architecture: {arch}")
