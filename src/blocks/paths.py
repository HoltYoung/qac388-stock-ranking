"""Pure-PyTorch temporal path blocks: OHLCV normalization, bar featurization, 1D-CNN, and GRU encoders."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

BAR_FEATURE_NAMES: tuple[str, ...] = (
    "open_rel",
    "high_rel",
    "low_rel",
    "close_rel",
    "hl_range",
    "ret_cc",
    "gap_co",
    "vol_rel",
)
N_BAR_FEATURES = len(BAR_FEATURE_NAMES)


def normalise_bar_windows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize causal raw OHLCV windows ``[n, L, 5]`` (NaN = missing bar) ending at day ``t``.

    Prices are mapped to ``log(P / ref_close)`` using each stock's latest valid close in the window;
    volume is mapped to ``log1p(V)`` minus its window mean. Returns ``(bars [n, L, 5], bars_mask [n, L])``.
    """
    w = np.asarray(w, dtype=np.float64)
    n, L = int(w.shape[0]), int(w.shape[1])
    if n == 0 or L == 0:
        return np.zeros((n, L, 5), dtype=np.float32), np.ones((n, L), dtype=bool)
    have = np.isfinite(w).all(axis=2)
    last = np.where(have.any(axis=1), L - 1 - np.argmax(have[:, ::-1], axis=1), -1)
    none = last < 0
    ref = w[np.arange(n), np.maximum(last, 0), 3]
    out = np.zeros((n, L, 5), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:, :, :4] = np.log(w[:, :, :4] / ref[:, None, None])
        lv = np.log1p(np.maximum(w[:, :, 4], 0.0))
    cnt = have.sum(axis=1)
    mean_lv = np.where(cnt > 0, np.where(have, lv, 0.0).sum(axis=1) / np.maximum(cnt, 1), 0.0)
    out[:, :, 4] = lv - mean_lv[:, None]
    out[~have] = 0.0
    out[none] = 0.0
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32), ~have


def bars_features(bars: Tensor, eps: float = 1e-6, clip: float = 10.0) -> Tensor:
    """Featurize an OHLCV path ``[n, L, 5]`` into 8 scale-invariant channels ``[n, L, 8]``:
    relative OHLC logs, high-low range, close-to-close return, overnight gap, and relative log volume.
    """
    b = bars if bars.is_floating_point() else bars.float()
    b = torch.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
    lo, lh, ll, lc = (torch.log(b[..., j].clamp_min(eps)) for j in range(4))
    ref = lc[:, -1:]
    zero = torch.zeros_like(lc[:, :1])
    ret_cc = torch.cat([zero, lc[:, 1:] - lc[:, :-1]], dim=1)
    gap_co = torch.cat([zero, lo[:, 1:] - lc[:, :-1]], dim=1)
    v = b[..., 4].clamp_min(0.0)
    vm = v.mean(dim=1, keepdim=True)
    vol_rel = torch.log((v + 1e-3 * vm + eps) / (vm + eps))
    feats = torch.stack([lo - ref, lh - ref, ll - ref, lc - ref, lh - ll, ret_cc, gap_co, vol_rel], dim=-1)
    return feats.clamp(-clip, clip)


class Conv1dEncoder(nn.Module):
    """Residual 1D-CNN encoder over per-stock causal OHLCV sequences ``[n, L, c_in] -> [n, d_model]``."""

    def __init__(
        self,
        c_in: int,
        d_model: int = 32,
        n_layers: int = 3,
        kernel_size: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv1d(int(c_in) if i == 0 else int(d_model), int(d_model), int(kernel_size), padding="same")
            for i in range(int(n_layers))
        )
        self.drop = nn.Dropout(float(dropout))
        self.out = nn.Linear(2 * int(d_model), int(d_model))

    def forward(self, x: Tensor) -> Tensor:
        h = x.transpose(1, 2)
        for i, conv in enumerate(self.convs):
            y = self.drop(F.gelu(conv(h)))
            h = h + y if i > 0 else y
        return self.out(torch.cat([h.mean(dim=2), h[:, :, -1]], dim=1))


class GRUEncoder(nn.Module):
    """Single- or multi-layer GRU encoder returning the final hidden state ``[n, L, c_in] -> [n, d_model]``."""

    def __init__(self, c_in: int, d_model: int = 64, n_layers: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.gru = nn.GRU(
            int(c_in),
            int(d_model),
            int(n_layers),
            batch_first=True,
            dropout=float(dropout) if int(n_layers) > 1 else 0.0,
        )

    def forward(self, x: Tensor) -> Tensor:
        _, h_n = self.gru(x)
        return h_n[-1]
