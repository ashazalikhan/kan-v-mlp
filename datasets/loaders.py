import math
from typing import Literal

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split
from torchvision import datasets, transforms


MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def _mnist_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )


def get_mnist_loaders(
    batch_size: int = 128,
    val_size: int = 10_000,
    seed: int = 0,
    data_root: str = "./data",
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    transform = _mnist_transform()
    train_full = datasets.MNIST(
        root=data_root, train=True, download=True, transform=transform
    )
    test_set = datasets.MNIST(
        root=data_root, train=False, download=True, transform=transform
    )

    train_size = len(train_full) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(
        train_full, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader


def _func_target(xy: torch.Tensor) -> torch.Tensor:
    x, y = xy[:, 0], xy[:, 1]
    return torch.exp(torch.sin(math.pi * x) + y ** 2).unsqueeze(1)


class FuncDataset(Dataset):
    """Synthetic regression: f(x, y) = exp(sin(pi*x) + y^2)."""

    def __init__(self, n_samples: int, seed: int, low: float = -1.0, high: float = 1.0):
        generator = torch.Generator().manual_seed(seed)
        xy = torch.rand(n_samples, 2, generator=generator) * (high - low) + low
        self.xy = xy
        self.target = _func_target(xy)

    def __len__(self):
        return self.xy.size(0)

    def __getitem__(self, idx):
        return self.xy[idx], self.target[idx]


def get_func_loaders(
    batch_size: int = 128,
    seed: int = 0,
    train_size: int = 10_000,
    val_size: int = 2_000,
    test_size: int = 2_000,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_set = FuncDataset(train_size, seed=seed)
    val_set = FuncDataset(val_size, seed=seed + 1)
    test_set = FuncDataset(test_size, seed=seed + 2)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader


def get_loaders(
    dataset: Literal["mnist", "func"],
    batch_size: int = 128,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    if dataset == "mnist":
        return get_mnist_loaders(batch_size=batch_size, seed=seed)
    if dataset == "func":
        return get_func_loaders(batch_size=batch_size, seed=seed)
    raise ValueError(f"Unknown dataset: {dataset}")
