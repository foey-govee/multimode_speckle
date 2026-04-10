import torch

from mmf_speckle.config import load_settings
from mmf_speckle.models import build_model


def test_baseline_model_output_shape() -> None:
    settings = load_settings("configs/base.yaml")
    model = build_model(settings)
    batch = torch.randn(4, settings.data.num_channels, settings.data.image_size, settings.data.image_size)
    logits = model(batch)
    assert logits.shape == (4, settings.data.num_classes)
