"""Fast, leak-free Parquet data loader, train-only robust standardizer, and causal OHLCV bar builder."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow.parquet as pq
import torch

IQR_TO_SIGMA = 1.3489795003921634  # norm.ppf(0.75) - norm.ppf(0.25)


@dataclass
class PanelIndex:
    """Compact session-indexed handle over the full union panel."""
    n_rows: int
    dates: np.ndarray            # [n_rows] str YYYY-MM-DD
    date_codes: np.ndarray       # [n_rows] int32 (0..n_dates-1)
    tickers: np.ndarray          # [n_rows] str
    uniq_dates: np.ndarray       # [n_dates] int32
    starts: np.ndarray           # [n_dates] int64 start row per session
    ends: np.ndarray             # [n_dates] int64 end row (exclusive) per session
    sec_ord: np.ndarray          # [n_rows] int32 ticker ordinal
    pos: np.ndarray              # [n_dates, n_sec] int32 row lookup (-1 if absent)


def load_panel_index(parquet_path: str | Path) -> PanelIndex:
    tbl = pq.read_table(parquet_path, columns=["date", "date_code", "ticker"])
    dates = tbl["date"].to_numpy(zero_copy_only=False).astype(str)
    codes = tbl["date_code"].to_numpy(zero_copy_only=False).astype(np.int32)
    tickers = tbl["ticker"].to_numpy(zero_copy_only=False).astype(str)
    n_rows = len(codes)

    uniq_dates, date_ord = np.unique(codes, return_inverse=True)
    _, sec_ord = np.unique(tickers, return_inverse=True)
    changes = np.where(np.diff(date_ord) != 0)[0] + 1
    starts = np.concatenate([[0], changes]).astype(np.int64)
    ends = np.concatenate([changes, [n_rows]]).astype(np.int64)
    pos = np.full((len(uniq_dates), int(sec_ord.max()) + 1), -1, dtype=np.int32)
    pos[date_ord, sec_ord] = np.arange(n_rows, dtype=np.int32)
    return PanelIndex(
        n_rows=n_rows,
        dates=dates,
        date_codes=codes,
        tickers=tickers,
        uniq_dates=uniq_dates.astype(np.int32),
        starts=starts,
        ends=ends,
        sec_ord=sec_ord.astype(np.int32),
        pos=pos,
    )


def load_columns_f32(parquet_path: str | Path, columns: Sequence[str]) -> np.ndarray:
    """Read a subset of float32 columns directly into a contiguous [n_rows, n_cols] float32 matrix."""
    tbl = pq.read_table(parquet_path, columns=list(columns))
    n = tbl.num_rows
    out = np.empty((n, len(columns)), dtype=np.float32)
    for j, c in enumerate(columns):
        out[:, j] = tbl[c].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    return out


def fit_and_apply_robust_standardizer(
    raw: np.ndarray,
    train_r0: int,
    train_r1: int,
    clip_sigmas: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit median/IQR standardizer strictly on [train_r0:train_r1] and apply everywhere.

    Returns:
        x: [n_rows, n_cols] float32 clipped to [-clip_sigmas, +clip_sigmas], NaN -> 0.0
        missing: [n_rows, n_cols] bool True where raw value was non-finite
    """
    train_slice = raw[train_r0:train_r1]
    n_cols = raw.shape[1]
    med = np.zeros(n_cols, dtype=np.float32)
    scale = np.ones(n_cols, dtype=np.float32)
    for j in range(n_cols):
        col = train_slice[:, j]
        fin = col[np.isfinite(col)]
        if fin.size > 0:
            q25, m50, q75 = np.percentile(fin, [25.0, 50.0, 75.0])
            sc = (q75 - q25) / IQR_TO_SIGMA
            med[j] = float(m50) if np.isfinite(m50) else 0.0
            scale[j] = float(sc) if (np.isfinite(sc) and sc > 1e-12) else 1.0

    missing = ~np.isfinite(raw)
    x = (raw - med[None, :]) / scale[None, :]
    np.clip(x, -float(clip_sigmas), float(clip_sigmas), out=x)
    x[missing] = 0.0
    return x.astype(np.float32, copy=False), missing


def normalise_windows_gpu(
    pos_gpu: torch.Tensor,
    bars_gpu: torch.Tensor,
    sec_ord_gpu: torch.Tensor,
    d_idx: int,
    s: int,
    e: int,
    lookback: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal per-stock OHLCV window normalization for one trading session [s:e].

    OHLC channels are log-scaled relative to each stock's latest finite close in the window;
    volume is log1p-scaled and centered by each stock's window mean. Zero look-ahead.
    """
    ids = sec_ord_gpu[s:e]
    n = ids.shape[0]
    lo = d_idx - lookback + 1
    d_range = torch.arange(lo, d_idx + 1, device=pos_gpu.device, dtype=torch.long)
    valid_d = d_range >= 0
    safe_d = d_range.clamp_min(0)
    w_idx = pos_gpu[safe_d][:, ids].t()  # [n, L]
    w_idx = torch.where(valid_d.unsqueeze(0), w_idx, torch.full_like(w_idx, -1))
    present = w_idx >= 0
    w = bars_gpu[w_idx.clamp_min(0).long()].float()  # [n, L, 5]
    w = torch.where(present.unsqueeze(-1), w, torch.full_like(w, float("nan")))

    have = torch.isfinite(w).all(dim=2)  # [n, L]
    any_have = have.any(dim=1)
    rev_idx = torch.argmax(have.flip(dims=[1]).to(torch.int32), dim=1)
    last = torch.where(any_have, lookback - 1 - rev_idx, torch.full_like(rev_idx, -1))
    none = last < 0
    ref = w[torch.arange(n, device=w.device), last.clamp_min(0), 3].clamp_min(1e-8)

    out = torch.zeros_like(w)
    out[:, :, :4] = torch.log(w[:, :, :4].clamp_min(1e-8) / ref[:, None, None])
    lv = torch.log1p(w[:, :, 4].clamp_min(0.0))
    cnt = have.sum(dim=1)
    mean_lv = torch.where(
        cnt > 0,
        torch.where(have, lv, torch.zeros_like(lv)).sum(dim=1) / cnt.clamp_min(1).float(),
        torch.zeros_like(cnt, dtype=w.dtype),
    )
    out[:, :, 4] = lv - mean_lv[:, None]
    out = torch.where(have.unsqueeze(-1), out, torch.zeros_like(out))
    out = torch.where(none[:, None, None], torch.zeros_like(out), out)
    out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    return out, ~have
