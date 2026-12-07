"""Basic 3-hidden-layer shrinking MLP (Gu, Kelly, & Xiu, 2020 style) in pure PyTorch."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from src.blocks.losses import mse_loss
from src.types import CrossSectionBatch, ModelSpec


class BasicMLP(nn.Module):
    """Feedforward MLP with 3 shrinking hidden layers (32 -> 16 -> 8), BatchNorm, ReLU, and Dropout."""

    def __init__(
        self,
        spec: ModelSpec,
        hidden_dims: tuple[int, ...] = (32, 16, 8),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = int(spec.n_columns)
        for h in hidden_dims:
            layers.extend([
                nn.Linear(d, int(h)),
                nn.BatchNorm1d(int(h)),
                nn.ReLU(),
                nn.Dropout(float(dropout)),
            ])
            d = int(h)
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, batch: CrossSectionBatch) -> Tensor:
        x = torch.nan_to_num(batch.x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return self.net(x).squeeze(-1)

    def compute_loss(self, scores: Tensor, batch: CrossSectionBatch) -> Tensor:
        assert batch.target is not None
        return mse_loss(scores, batch.target, batch.weight)
