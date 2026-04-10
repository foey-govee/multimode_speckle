"""Download MNIST and export to the folder layout expected by the framework.

Usage:
    python scripts/prepare_mnist.py [--samples-per-class 500]

Creates:
    data/raw/train/<digit>/XXXXX.png
    data/raw/val/<digit>/XXXXX.png
    data/raw/test/<digit>/XXXXX.png
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image
from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "_mnist_cache"


def export_split(
    dataset: datasets.MNIST,
    split_name: str,
    max_per_class: int | None,
) -> dict[str, int]:
    """Save images grouped by label into *split_name* folders."""
    by_class: dict[int, list[int]] = {}
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        by_class.setdefault(label, []).append(idx)

    counts: dict[str, int] = {}
    for label, indices in sorted(by_class.items()):
        class_name = str(label)
        out_dir = RAW_DIR / split_name / class_name
        out_dir.mkdir(parents=True, exist_ok=True)

        if max_per_class and len(indices) > max_per_class:
            indices = random.sample(indices, max_per_class)

        for i, idx in enumerate(indices):
            img, _ = dataset[idx]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            img.save(out_dir / f"{i:05d}.png")

        counts[class_name] = len(indices)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MNIST for framework testing")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=500,
        help="Max images per class per split (default 500, use 0 for all)",
    )
    args = parser.parse_args()
    max_per_class = args.samples_per_class or None

    random.seed(42)

    print("Downloading MNIST (train) ...")
    full_train = datasets.MNIST(str(CACHE_DIR), train=True, download=True)
    print("Downloading MNIST (test) ...")
    test_set = datasets.MNIST(str(CACHE_DIR), train=False, download=True)

    # Split the official train set into train (80%) and val (20%)
    n = len(full_train)
    all_indices = list(range(n))
    random.shuffle(all_indices)
    split_point = int(n * 0.8)

    class TrainSubset:
        def __init__(self, ds: datasets.MNIST, indices: list[int]) -> None:
            self.ds = ds
            self.indices = indices

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, idx: int) -> tuple:
            return self.ds[self.indices[idx]]

    train_sub = TrainSubset(full_train, all_indices[:split_point])
    val_sub = TrainSubset(full_train, all_indices[split_point:])

    print(f"\nExporting train split (max {max_per_class or 'all'} per class) ...")
    train_counts = export_split(train_sub, "train", max_per_class)
    print(f"  -> classes: {train_counts}")

    print(f"Exporting val split (max {max_per_class or 'all'} per class) ...")
    val_counts = export_split(val_sub, "val", max_per_class)
    print(f"  -> classes: {val_counts}")

    print(f"Exporting test split (max {max_per_class or 'all'} per class) ...")
    test_counts = export_split(test_set, "test", max_per_class)
    print(f"  -> classes: {test_counts}")

    total = sum(train_counts.values()) + sum(val_counts.values()) + sum(test_counts.values())
    print(f"\nDone! Total images exported: {total}")
    print(f"Data location: {RAW_DIR}")
    print("\nNext step: update configs/base.yaml and run:")
    print("  python scripts/train.py --config configs/base.yaml")


if __name__ == "__main__":
    main()
