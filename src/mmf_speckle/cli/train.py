from __future__ import annotations

import argparse

from mmf_speckle.config import load_settings
from mmf_speckle.data import build_dataloaders
from mmf_speckle.engine import train_model
from mmf_speckle.models import build_model
from mmf_speckle.utils import get_device, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a speckle recognition model.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to YAML config.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = load_settings(args.config)
    set_seed(settings.experiment.seed)
    train_loader, val_loader, _, class_names = build_dataloaders(settings)
    model = build_model(settings)
    device = get_device()
    history = train_model(model, train_loader, val_loader, class_names, settings, device)
    print(f"Training complete. Best checkpoint: {history['best_checkpoint']}")


if __name__ == "__main__":
    main()
