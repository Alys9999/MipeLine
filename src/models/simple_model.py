"""Simple LightningModule for classification demos."""
from __future__ import annotations

import torch
from pytorch_lightning import LightningModule
from torch import nn
from torchmetrics.classification import Accuracy

from src.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("simple_classifier")
class SimpleClassifier(LightningModule):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.criterion = nn.CrossEntropyLoss()
        self.train_acc = Accuracy(task="multiclass", num_classes=output_dim)
        self.val_acc = Accuracy(task="multiclass", num_classes=output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _step(self, batch, stage: str) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (
            self.train_acc(logits, y) if stage == "train" else self.val_acc(logits, y)
        )
        self.log(f"{stage}_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:  # pragma: no cover - PL handles
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx: int) -> None:  # pragma: no cover - PL handles
        self._step(batch, "val")

    def configure_optimizers(self):  # pragma: no cover - simple passthrough
        return torch.optim.Adam(
            self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )
