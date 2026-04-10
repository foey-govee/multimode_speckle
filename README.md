# Multimode Fiber Speckle Recognition

This repository is a research-ready scaffold for a graduation project on multimode fiber output speckle recognition with deep learning. It is designed so you can plug in a labeled dataset later without rewriting the whole training stack.

## What is included

- `src` layout with a real Python package
- YAML-driven experiment configuration
- Flexible dataset loader
  - class-folder layout
  - CSV manifest layout
- Baseline CNN model for quick experiments
- Training, evaluation, and prediction entrypoints
- Checkpoint saving and metrics logging
- Minimal tests

## Recommended layout

You can use either of these two dataset formats.

### Option 1: Folder-based labels

```text
data/raw/
  train/
    class_a/
      img_001.png
    class_b/
      img_002.png
  val/
    class_a/
    class_b/
  test/
    class_a/
    class_b/
```

### Option 2: CSV manifest

```text
data/raw/images/
  sample_001.png
  sample_002.png

data/splits/train.csv
data/splits/val.csv
data/splits/test.csv
```

CSV columns:

```text
image_path,label
sample_001.png,class_a
sample_002.png,class_b
```

`image_path` can be relative to the configured `image_root`.

## Quick start

Load the Python and PyTorch environment you already installed:

```bash
source ~/.zshrc
usepytorch
```

Install the local project package:

```bash
pip install -e ".[dev]"
```

Run a training job:

```bash
python scripts/train.py --config configs/base.yaml
```

Evaluate a checkpoint:

```bash
python scripts/evaluate.py --config configs/base.yaml --checkpoint outputs/checkpoints/best.pt
```

Predict on one image:

```bash
python scripts/predict.py --config configs/base.yaml --checkpoint outputs/checkpoints/best.pt --input path/to/image.png
```

## Project structure

```text
configs/                  Experiment configs
data/                     Data placeholders and split manifests
outputs/                  Checkpoints, logs, predictions
scripts/                  Lightweight launcher scripts
src/mmf_speckle/          Core package
tests/                    Basic tests
```

## Notes for your topic

- Speckle images are often grayscale. The scaffold supports `num_channels: 1`.
- If your recognition target later becomes regression instead of classification, the training and model heads should be changed accordingly.
- If your dataset has repeated captures per fiber state, you should split by state or acquisition group instead of random image-level splitting to avoid leakage.

## Next recommended steps

1. Put one small subset of real images into `data/raw`.
2. Update `configs/base.yaml` with the true class count and dataset paths.
3. Run one baseline experiment and inspect logs.
4. Replace the baseline CNN with a stronger model after the pipeline is stable.

