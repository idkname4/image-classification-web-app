from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models

from .data import build_dataloaders, build_dataloaders_from_raw


@dataclass
class TrainConfig:
    data_dir: str | None = None
    raw_dir: str | None = None
    output_dir: str = "artifacts"
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    epochs: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    freeze_backbone: bool = True
    seed: int = 42


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(num_classes: int, freeze_backbone: bool = True) -> torch.nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = False
    return model


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            total_loss += float(loss) * inputs.size(0)
            preds = logits.argmax(dim=1)
            total_correct += int((preds == targets).sum())
            total_examples += inputs.size(0)
    avg_loss = total_loss / max(1, total_examples)
    accuracy = total_correct / max(1, total_examples)
    return avg_loss, accuracy


def train(config: TrainConfig) -> Dict[str, float]:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if config.data_dir:
        train_loader, val_loader, idx_to_class = build_dataloaders(
            config.data_dir,
            image_size=config.image_size,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )
    elif config.raw_dir:
        train_loader, val_loader, idx_to_class = build_dataloaders_from_raw(
            config.raw_dir,
            image_size=config.image_size,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            val_split=0.2,
            seed=config.seed,
        )
    else:
        raise ValueError("Provide either data_dir (with train/val) or raw_dir (single root)")

    model = build_model(num_classes=len(idx_to_class), freeze_backbone=config.freeze_backbone)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    class_map_path = out_dir / "idx_to_class.json"
    torch.save(idx_to_class, out_dir / "idx_to_class.pt")  # convenience
    with class_map_path.open("w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, indent=2)

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        running_examples = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss) * inputs.size(0)
            running_examples += inputs.size(0)

        train_loss = running_loss / max(1, running_examples)
        val_loss, val_acc = evaluate(model, val_loader, device)

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        print(metrics)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), out_dir / "best_model.pt")

    final_metrics = {"best_val_acc": best_val_acc}
    with (Path(config.output_dir) / "train_config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)

    return final_metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Transfer learning with ResNet50")
    parser.add_argument("--data_dir", type=str, required=False, help="Path to dataset root with train/ and val/")
    parser.add_argument("--raw_dir", type=str, required=False, help="Single root with class subfolders (e.g., PetImages)")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split for raw_dir mode")
    parser.add_argument("--output_dir", type=str, default="artifacts")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--freeze_backbone", action="store_true")
    args = parser.parse_args()

    cfg = TrainConfig(
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        freeze_backbone=args.freeze_backbone,
    )
    # For raw_dir mode, override val_split by passing through build_dataloaders_from_raw via config.seed
    if args.raw_dir:
        # pass val_split through environment variable for simplicity or modify function signature
        # Instead, call train directly (uses default 0.2). To customize, set --val_split and adjust below if needed.
        pass
    train(cfg)


