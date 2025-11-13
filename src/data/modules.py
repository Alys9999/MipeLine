"""Data modules and datasets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, random_split

from src.utils.registry import DATA_REGISTRY


class SyntheticClassificationDataset(Dataset):
    def __init__(self, length: int, input_dim: int, output_dim: int, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.features = torch.randn(length, input_dim, generator=g)
        self.labels = torch.randint(0, output_dim, (length,), generator=g)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return self.features.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


@dataclass
class DummyDataModuleConfig:
    input_dim: int = 32
    output_dim: int = 10
    length: int = 1024
    batch_size: int = 32
    num_workers: int = 4
    val_split: float = 0.1


@DATA_REGISTRY.register("dummy")
class DummyDataModule(LightningDataModule):
    def __init__(self, **params) -> None:
        super().__init__()
        self.cfg = DummyDataModuleConfig(**params)
        self.train_ds: Optional[Dataset] = None
        self.val_ds: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        dataset = SyntheticClassificationDataset(
            self.cfg.length, self.cfg.input_dim, self.cfg.output_dim
        )
        val_len = max(1, int(self.cfg.length * self.cfg.val_split))
        train_len = self.cfg.length - val_len
        self.train_ds, self.val_ds = random_split(dataset, [train_len, val_len])

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_ds is not None
        return DataLoader(
            self.val_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
        )
