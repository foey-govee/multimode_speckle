from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from mmf_speckle.config import Settings


@dataclass(slots=True)
class ImageRecord:
    image_path: Path
    label_index: int


def _build_transform(settings: Settings, train: bool) -> transforms.Compose:
    num_channels = settings.data.num_channels
    mean = settings.data.normalization_mean
    std = settings.data.normalization_std
    image_size = settings.data.image_size

    if len(mean) != num_channels or len(std) != num_channels:
        raise ValueError("normalization_mean/std must match num_channels.")

    ops: list[transforms.Transform] = [transforms.Resize((image_size, image_size))]
    if train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=5),
            ]
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


def _load_records_from_folder(data_dir: Path) -> tuple[list[ImageRecord], list[str]]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_dirs = [path for path in sorted(data_dir.iterdir()) if path.is_dir()]
    if not class_dirs:
        raise ValueError(f"No class directories found under {data_dir}")

    class_names = [path.name for path in class_dirs]
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    records: list[ImageRecord] = []

    for class_dir in class_dirs:
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                records.append(ImageRecord(image_path=image_path, label_index=class_to_idx[class_dir.name]))

    if not records:
        raise ValueError(f"No images found under {data_dir}")

    return records, class_names


def _load_records_from_csv(csv_path: Path, image_root: Path) -> tuple[list[ImageRecord], list[str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV split file not found: {csv_path}")

    rows: list[tuple[Path, str]] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required_columns = {"image_path", "label"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} must contain columns: image_path,label")
        for row in reader:
            rows.append((image_root / row["image_path"], row["label"]))

    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    class_names = sorted({label for _, label in rows})
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    records = [ImageRecord(image_path=path, label_index=class_to_idx[label]) for path, label in rows]
    return records, class_names


class SpeckleDataset(Dataset[tuple]):
    def __init__(
        self,
        records: list[ImageRecord],
        transform: transforms.Compose,
        num_channels: int,
    ) -> None:
        self.records = records
        self.transform = transform
        self.num_channels = num_channels

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple:
        record = self.records[index]
        image = Image.open(record.image_path)
        image = image.convert("L" if self.num_channels == 1 else "RGB")
        tensor = self.transform(image)
        return tensor, record.label_index


def _resolve_split(
    split_name: str,
    settings: Settings,
) -> tuple[list[ImageRecord], list[str]]:
    image_root = Path(settings.data.image_root)
    csv_path = getattr(settings.data, f"{split_name}_csv")
    dir_path = Path(getattr(settings.data, f"{split_name}_dir"))
    if csv_path:
        return _load_records_from_csv(Path(csv_path), image_root)
    return _load_records_from_folder(dir_path)


def build_dataloaders(settings: Settings) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    train_records, train_classes = _resolve_split("train", settings)
    val_records, val_classes = _resolve_split("val", settings)
    test_records, test_classes = _resolve_split("test", settings)

    if train_classes != val_classes or train_classes != test_classes:
        raise ValueError("Train/val/test class definitions do not match.")

    if settings.data.class_names and settings.data.class_names != train_classes:
        raise ValueError("Configured class_names do not match discovered classes.")

    if settings.data.num_classes != len(train_classes):
        raise ValueError(
            f"Configured num_classes={settings.data.num_classes} does not match discovered "
            f"classes={len(train_classes)}."
        )

    loader_kwargs = {
        "batch_size": settings.data.batch_size,
        "num_workers": settings.data.num_workers,
        "pin_memory": settings.data.pin_memory,
    }

    train_dataset = SpeckleDataset(
        records=train_records,
        transform=_build_transform(settings, train=True),
        num_channels=settings.data.num_channels,
    )
    val_dataset = SpeckleDataset(
        records=val_records,
        transform=_build_transform(settings, train=False),
        num_channels=settings.data.num_channels,
    )
    test_dataset = SpeckleDataset(
        records=test_records,
        transform=_build_transform(settings, train=False),
        num_channels=settings.data.num_channels,
    )

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader, train_classes
