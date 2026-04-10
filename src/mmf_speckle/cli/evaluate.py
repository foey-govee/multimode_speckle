from __future__ import annotations

import argparse

import torch
from torch import nn

from mmf_speckle.config import load_settings
from mmf_speckle.data import build_dataloaders
from mmf_speckle.engine import evaluate_model
from mmf_speckle.models import build_model
from mmf_speckle.utils import dump_json, get_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained speckle model.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = load_settings(args.config)
    _, _, test_loader, _ = build_dataloaders(settings)
    model = build_model(settings)
    device = get_device()
    checkpoint_path = args.checkpoint or settings.eval.checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    result = evaluate_model(model, test_loader, nn.CrossEntropyLoss(), device, desc="Test")
    payload = {
        "checkpoint": checkpoint_path,
        "test_loss": result.loss,
        "test_accuracy": result.accuracy,
    }
    dump_json(payload, f"{settings.experiment.output_dir}/logs/evaluation.json")
    print(payload)


if __name__ == "__main__":
    main()
