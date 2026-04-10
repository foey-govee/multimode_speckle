from __future__ import annotations

from torch import nn

from mmf_speckle.config import Settings
from mmf_speckle.models.baseline_cnn import BaselineCNN


def build_model(settings: Settings) -> nn.Module:
    if settings.model.name == "baseline_cnn":
        return BaselineCNN(
            num_channels=settings.data.num_channels,
            num_classes=settings.data.num_classes,
            dropout=settings.model.dropout,
        )
    raise ValueError(f"Unsupported model: {settings.model.name}")
