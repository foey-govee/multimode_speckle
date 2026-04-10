from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from mmf_speckle.config import load_settings
from mmf_speckle.models import build_model
from mmf_speckle.utils import dump_json, get_device


def _build_eval_transform(image_size: int, mean: list[float], std: list[float]) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict on speckle images.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path.")
    parser.add_argument("--input", required=True, help="Path to an image file.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = load_settings(args.config)
    device = get_device()
    checkpoint_path = args.checkpoint or settings.predict.checkpoint_path

    model = build_model(settings)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    class_names = checkpoint["class_names"]
    model.to(device)
    model.eval()

    image = Image.open(Path(args.input))
    image = image.convert("L" if settings.data.num_channels == 1 else "RGB")
    transform = _build_eval_transform(
        image_size=settings.data.image_size,
        mean=settings.data.normalization_mean,
        std=settings.data.normalization_std,
    )
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        top_probabilities, top_indices = probabilities.topk(k=min(settings.predict.top_k, len(class_names)))

    predictions = [
        {"label": class_names[index], "probability": float(score)}
        for score, index in zip(top_probabilities.tolist(), top_indices.tolist(), strict=True)
    ]
    payload = {"input": args.input, "predictions": predictions}
    dump_json(payload, f"{settings.experiment.output_dir}/predictions/latest_prediction.json")

    print(f"\n{'='*40}")
    print(f"  Input:  {args.input}")
    print(f"{'='*40}")
    print(f"  {'Rank':<6}{'Label':<12}{'Probability':>12}")
    print(f"  {'-'*30}")
    for rank, pred in enumerate(predictions, 1):
        bar = "█" * int(pred["probability"] * 20)
        print(f"  {rank:<6}{pred['label']:<12}{pred['probability']:>10.2%}  {bar}")
    print(f"{'='*40}\n")


if __name__ == "__main__":
    main()
