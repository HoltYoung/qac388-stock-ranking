"""Single-layer linear baseline written directly in PyTorch."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from src.blocks.losses import mse_loss
from src.types import CrossSectionBatch, ModelSpec


class LinearRanker(nn.Module):
    """Single linear layer mapping standardized stock features to a 10-day return rank score."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.linear = nn.Linear(int(spec.n_columns), 1)

    def forward(self, batch: CrossSectionBatch) -> Tensor:
        x = torch.nan_to_num(batch.x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return self.linear(x).squeeze(-1)

    def compute_loss(self, scores: Tensor, batch: CrossSectionBatch) -> Tensor:
        assert batch.target is not None
        return mse_loss(scores, batch.target, batch.weight)
