from pathlib import Path

from PIL import Image

from mmf_speckle.config import load_settings
from mmf_speckle.data import build_dataloaders


def _save_image(path: Path) -> None:
    image = Image.new("L", (32, 32), color=128)
    image.save(path)


def test_build_dataloaders_from_folders(tmp_path: Path) -> None:
    for split in ("train", "val", "test"):
        for class_name in ("class_a", "class_b"):
            class_dir = tmp_path / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            _save_image(class_dir / f"{class_name}_0.png")

    settings = load_settings("configs/base.yaml")
    settings.data.train_dir = str(tmp_path / "train")
    settings.data.val_dir = str(tmp_path / "val")
    settings.data.test_dir = str(tmp_path / "test")
    settings.data.num_classes = 2

    train_loader, val_loader, test_loader, class_names = build_dataloaders(settings)

    assert class_names == ["class_a", "class_b"]
    assert len(train_loader.dataset) == 2
    assert len(val_loader.dataset) == 2
    assert len(test_loader.dataset) == 2
