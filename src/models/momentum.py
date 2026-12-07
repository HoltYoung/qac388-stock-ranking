"""Causal 12-1 month price momentum baseline (Jegadeesh & Titman, 1993)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_momentum_12_1(
    prices: pd.DataFrame,
    ticker_col: str = "ticker",
    date_col: str = "date",
    close_col: str = "Close",
    lookback_days: int = 252,
    skip_days: int = 21,
) -> pd.Series:
    """Compute causal 12-month momentum skipping the most recent month: Close(t-21) / Close(t-252) - 1."""
    df = prices.sort_values([ticker_col, date_col], kind="mergesort")
    g = df.groupby(ticker_col, sort=False)[close_col]
    c_recent = g.shift(skip_days)
    c_past = g.shift(lookback_days)
    mom = np.where((c_past > 0) & np.isfinite(c_recent) & np.isfinite(c_past), c_recent / c_past - 1.0, np.nan)
    return pd.Series(mom.astype(np.float32), index=df.index, name="momentum_12_1").reindex(prices.index)
