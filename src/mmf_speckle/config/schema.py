from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ExperimentConfig:
    name: str = "baseline_cnn"
    seed: int = 42
    output_dir: str = "outputs"


@dataclass(slots=True)
class DataConfig:
    image_root: str = "data/raw"
    train_dir: str = "data/raw/train"
    val_dir: str = "data/raw/val"
    test_dir: str = "data/raw/test"
    train_csv: str | None = None
    val_csv: str | None = None
    test_csv: str | None = None
    num_classes: int = 2
    class_names: list[str] = field(default_factory=list)
    image_size: int = 224
    num_channels: int = 1
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False
    normalization_mean: list[float] = field(default_factory=lambda: [0.5])
    normalization_std: list[float] = field(default_factory=lambda: [0.5])


@dataclass(slots=True)
class ModelConfig:
    name: str = "baseline_cnn"
    dropout: float = 0.2


@dataclass(slots=True)
class TrainConfig:
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    checkpoint_name: str = "best.pt"
    log_interval: int = 10


@dataclass(slots=True)
class EvalConfig:
    checkpoint_path: str = "outputs/checkpoints/best.pt"


@dataclass(slots=True)
class PredictConfig:
    checkpoint_path: str = "outputs/checkpoints/best.pt"
    top_k: int = 3


@dataclass(slots=True)
class Settings:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    predict: PredictConfig = field(default_factory=PredictConfig)


def _merge_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    for key, value in values.items():
        if not hasattr(instance, key):
            raise KeyError(f"Unknown config field: {instance.__class__.__name__}.{key}")
        setattr(instance, key, value)
    return instance


def load_settings(config_path: str | Path) -> Settings:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle) or {}

    settings = Settings()
    for section_name, section_values in raw_config.items():
        if not hasattr(settings, section_name):
            raise KeyError(f"Unknown config section: {section_name}")
        section = getattr(settings, section_name)
        if not isinstance(section_values, dict):
            raise TypeError(f"Config section '{section_name}' must be a mapping.")
        _merge_dataclass(section, section_values)
    return settings
