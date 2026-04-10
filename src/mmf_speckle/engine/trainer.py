from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from mmf_speckle.config import Settings
from mmf_speckle.engine.evaluator import evaluate_model
from mmf_speckle.utils import dump_json


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    class_names: list[str],
    settings: Settings,
    device: torch.device,
) -> dict:
    output_dir = Path(settings.experiment.output_dir)
    checkpoints_dir = output_dir / "checkpoints"
    logs_dir = output_dir / "logs"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=settings.train.learning_rate,
        weight_decay=settings.train.weight_decay,
    )

    history: dict[str, list[float] | list[dict] | str] = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "class_names": class_names,
        "device": str(device),
    }

    best_accuracy = float("-inf")
    best_checkpoint_path = checkpoints_dir / settings.train.checkpoint_name
    last_checkpoint_path = checkpoints_dir / "last.pt"

    model.to(device)
    for epoch in range(1, settings.train.epochs + 1):
        model.train()
        running_loss = 0.0
        samples_seen = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{settings.train.epochs}")
        for step, (inputs, targets) in enumerate(progress_bar, start=1):
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            samples_seen += inputs.size(0)
            average_loss = running_loss / max(samples_seen, 1)
            if step % settings.train.log_interval == 0 or step == 1:
                progress_bar.set_postfix(train_loss=f"{average_loss:.4f}")

        train_loss = running_loss / max(samples_seen, 1)
        val_result = evaluate_model(model, val_loader, criterion, device, desc="Validation")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_result.loss)
        history["val_accuracy"].append(val_result.accuracy)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "class_names": class_names,
            "config": asdict(settings),
        }
        torch.save(checkpoint, last_checkpoint_path)
        if val_result.accuracy > best_accuracy:
            best_accuracy = val_result.accuracy
            torch.save(checkpoint, best_checkpoint_path)

    history["best_checkpoint"] = str(best_checkpoint_path)
    dump_json(history, logs_dir / "training_history.json")
    return history
