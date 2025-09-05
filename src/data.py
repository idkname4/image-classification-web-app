from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, SubsetRandomSampler


def build_dataloaders(
    data_dir: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, dict[int, str]]:
    """Create train/val dataloaders from ImageFolder and return class index->name map.

    Expects directory structure:

    data_dir/
      train/
        class_a/ *.jpg
        class_b/ *.jpg
      val/
        class_a/ *.jpg
        class_b/ *.jpg
    """

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    val_tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_ds = datasets.ImageFolder(Path(data_dir) / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(Path(data_dir) / "val", transform=val_tf)

    class_to_idx = train_ds.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, idx_to_class


def build_dataloaders_from_raw(
    raw_dir: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, Dict[int, str]]:
    """Create train/val dataloaders by splitting a single ImageFolder root.

    Expects structure:
    raw_dir/
      Cat/ *.jpg
      Dog/ *.jpg
      <class>/ *.jpg
    """
    if not 0.0 < val_split < 1.0:
        raise ValueError("val_split must be between 0 and 1")

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    dataset = datasets.ImageFolder(Path(raw_dir), transform=tf)
    class_to_idx = dataset.class_to_idx
    idx_to_class: Dict[int, str] = {v: k for k, v in class_to_idx.items()}

    # Stratified split by class
    generator = torch.Generator().manual_seed(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []
    targets = dataset.targets  # type: ignore[attr-defined]
    num_classes = len(idx_to_class)
    for class_index in range(num_classes):
        class_indices = [i for i, y in enumerate(targets) if int(y) == class_index]
        perm = torch.randperm(len(class_indices), generator=generator).tolist()
        class_indices = [class_indices[i] for i in perm]
        split = max(1, int(len(class_indices) * (1.0 - val_split)))
        train_indices.extend(class_indices[:split])
        val_indices.extend(class_indices[split:])

    train_sampler = SubsetRandomSampler(train_indices, generator=generator)
    val_sampler = SubsetRandomSampler(val_indices, generator=generator)

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, idx_to_class


