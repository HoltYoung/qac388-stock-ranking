"""Core data structures for cross-sectional stock ranking models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class ModelSpec:
    """Resolved feature schema passed to a model constructor for a walk-forward fold."""

    n_columns: int
    column_names: Sequence[str]
    groups: Mapping[str, Sequence[int]] | None = None
    targets: Sequence[str] = ("target_10d",)
    horizon: int = 10
    raw_bars: bool = False
    raw_bars_lookback: int = 0


@dataclass
class CrossSectionBatch:
    """One trading day's cross-section of stocks."""

    x: Tensor                                                # [n_stocks, n_columns] standardized features
    mask: Tensor | None = None                               # [n_stocks, n_columns] True where feature was missing
    bars: Tensor | None = None                               # [n_stocks, L, 5] normalized causal OHLCV bars
    bars_mask: Tensor | None = None                          # [n_stocks, L] True where bar was missing
    target: Tensor | None = None                             # [n_stocks] primary 10-day return / ranked target
    aux_targets: Mapping[str, Tensor] | None = None          # optional auxiliary horizon targets (e.g. 5d, 21d)
    aux_target_masks: Mapping[str, Tensor] | None = None     # True where auxiliary target is missing
    weight: Tensor | None = None                             # optional per-stock sample weight
