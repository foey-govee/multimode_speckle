from pathlib import Path

from mmf_speckle.config import load_settings


def test_load_settings_reads_yaml() -> None:
    settings = load_settings(Path("configs/base.yaml"))
    assert settings.experiment.name == "baseline_cnn"
    assert settings.data.num_channels == 1
    assert settings.model.name == "baseline_cnn"
