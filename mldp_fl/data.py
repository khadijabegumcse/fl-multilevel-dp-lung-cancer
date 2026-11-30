"""Datasets and hospital partitioning.

Real data is read from an ImageFolder layout (one sub-folder per class), which
covers LC25000 (lung subset) and IQ-OTH/NCCD. A synthetic dataset is provided
only for smoke tests and CI; it is not medical data.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    steps = [transforms.Resize((image_size, image_size))]
    if train:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
    steps += [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
    return transforms.Compose(steps)


class SyntheticImages(Dataset):
    """Class-dependent stripe patterns plus noise. For tests only."""

    def __init__(self, n: int, num_classes: int = 3, image_size: int = 32, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.targets = torch.randint(0, num_classes, (n,), generator=g)
        x = torch.randn(n, 3, image_size, image_size, generator=g) * 0.5
        grid = torch.linspace(0, 1, image_size)
        for c in range(num_classes):
            idx = self.targets == c
            stripes = torch.sin(2 * math.pi * (c + 1) * 2 * grid)[None, None, None, :]
            x[idx] += 0.8 * stripes + 0.3 * (c - (num_classes - 1) / 2)
        self.x = x
        self.classes = [f"class_{i}" for i in range(num_classes)]

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i: int):
        return self.x[i], int(self.targets[i])


def targets_of(ds: Dataset) -> np.ndarray:
    """Return integer labels for an ImageFolder, Subset or SyntheticImages."""
    if isinstance(ds, Subset):
        return targets_of(ds.dataset)[np.asarray(ds.indices)]
    t = getattr(ds, "targets")
    return t.numpy() if torch.is_tensor(t) else np.asarray(t)


def classes_of(ds: Dataset) -> list[str]:
    return classes_of(ds.dataset) if isinstance(ds, Subset) else list(ds.classes)


def load_datasets(data_dir: str | None, image_size: int, test_size: float, seed: int,
                  synthetic: bool = False, synthetic_samples: int = 600):
    """Return (train, test) datasets.

    If ``data_dir`` holds ``train/`` and ``test/`` folders they are used as given;
    otherwise one ImageFolder is split into stratified train and test parts.
    """
    if synthetic:
        full = SyntheticImages(synthetic_samples, image_size=image_size, seed=seed)
        idx = np.arange(len(full))
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed,
                                  stratify=targets_of(full))
        return Subset(full, tr), Subset(full, te)

    if data_dir is None:
        raise ValueError("Give --data-dir, or --synthetic for a smoke test.")
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data folder not found: {root}")
    if (root / "train").is_dir() and (root / "test").is_dir():
        return (datasets.ImageFolder(root / "train", build_transforms(image_size, True)),
                datasets.ImageFolder(root / "test", build_transforms(image_size, False)))

    train_view = datasets.ImageFolder(root, build_transforms(image_size, True))
    test_view = datasets.ImageFolder(root, build_transforms(image_size, False))
    idx = np.arange(len(train_view))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed,
                              stratify=train_view.targets)
    return Subset(train_view, tr), Subset(test_view, te)


def partition(labels: np.ndarray, num_clients: int, scheme: str = "iid",
              alpha: float = 0.5, seed: int = 0, min_size: int = 10) -> list[np.ndarray]:
    """Split sample indices across hospitals.

    ``iid`` shuffles and splits evenly. ``dirichlet`` draws each class's share per
    hospital from Dir(alpha), giving label skew; smaller alpha means more skew.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    if num_clients < 1 or num_clients > n:
        raise ValueError("num_clients must be between 1 and the number of samples")
    if scheme == "iid":
        return [np.sort(p) for p in np.array_split(rng.permutation(n), num_clients)]
    if scheme != "dirichlet":
        raise ValueError(f"Unknown partition scheme: {scheme}")

    classes = np.unique(labels)
    min_size = min(min_size, n // num_clients)
    for _ in range(1000):
        parts: list[list[int]] = [[] for _ in range(num_clients)]
        for c in classes:
            idx = rng.permutation(np.where(labels == c)[0])
            shares = rng.dirichlet(np.full(num_clients, alpha))
            cuts = (np.cumsum(shares) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.asarray(p, dtype=int)) for p in parts]
    raise RuntimeError("Could not draw a Dirichlet split with the requested min_size; "
                       "raise alpha or lower the number of hospitals.")
