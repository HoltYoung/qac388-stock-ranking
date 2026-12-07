"""GRU + Latent Factor Set Attention network for cross-sectional factor-momentum timing.

Each stock token fuses:
  1. Factor-exposure MLP embedding over style/fundamental/risk columns,
  2. A recurrent GRUEncoder over the stock's 42-session causal OHLCV bar path, and
  3. A realized-return summary projection.

A static MLP produces baseline 3-horizon predictions (10d, 5d, 21d), while a contextual branch
(ContextGate + 2 x InducedSetAttention with 16 learned latent factor portfolios) outputs a
zero-initialized cross-sectional residual adjustment. Trained with tail-weighted soft-rank IC
plus a small MSE scale anchor across all three horizons.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from src.blocks import (
    ContextGate,
    GRUEncoder,
    InducedSetAttention,
    ScaleLayer,
    bars_features,
    mse_loss,
    rank_gauss,
    rank_ic_loss,
    xs_standardize,
)
from src.types import CrossSectionBatch, ModelSpec

D_EXP = 64
D_PATH = 64
D_SUMM = 32
D_MODEL = 128
N_HEADS = 4
N_INDUCING = 16
N_SET_BLOCKS = 2
DROPOUT = 0.1

AUX_NAMES = ("target_5d", "target_21d")
HEAD_WEIGHTS = (1.0, 0.3, 0.4)
STATIC_LOSS_WEIGHT = 0.3
MSE_ANCHOR = 0.05
TAIL_ALPHA = 0.5
SOFT_RANK_TAU = 0.1
MIN_VALID = 10


def _tail_rank_term(s: Tensor, y_raw: Tensor, missing: Tensor | None, w_base: Tensor | None) -> Tensor:
    m = torch.isfinite(y_raw) & torch.isfinite(s)
    if missing is not None:
        m = m & (~missing.bool())
    if w_base is not None:
        m = m & torch.isfinite(w_base)
    if int(m.sum()) < MIN_VALID:
        return s.sum() * 0.0
    y = torch.nan_to_num(rank_gauss(y_raw[m].float()), nan=0.0)
    w = 1.0 + TAIL_ALPHA * (y * y).clamp(max=6.0)
    if w_base is not None:
        w = w * w_base[m].float().clamp(min=0.0)
    sm = s[m]
    return rank_ic_loss(sm, y, tau=SOFT_RANK_TAU, weight=w) + MSE_ANCHOR * mse_loss(sm, y, w)


class GRUSetAttentionNet(nn.Module):
    """GRU path encoder + static/contextual Induced Set Attention residual timing model."""

    def __init__(self, spec: ModelSpec, dropout: float = DROPOUT) -> None:
        super().__init__()
        n_cols = int(spec.n_columns)
        groups = dict(spec.groups) if spec.groups else {}
        path_idx = [int(i) for i in groups.get("path", [])]
        exp_idx = [int(i) for i in groups.get("exposure", [])]
        if not path_idx:
            k = max(1, min(16, n_cols // 4))
            path_idx = list(range(n_cols - k, n_cols))
        if not exp_idx:
            exp_idx = [i for i in range(n_cols) if i not in set(path_idx)] or list(path_idx)

        self.register_buffer("exp_idx", torch.tensor(exp_idx, dtype=torch.long), persistent=False)
        self.register_buffer("path_idx", torch.tensor(path_idx, dtype=torch.long), persistent=False)
        n_exp, n_path = len(exp_idx), len(path_idx)

        self.use_bars = bool(spec.raw_bars) and int(spec.raw_bars_lookback) > 0
        self.exp_enc = nn.Sequential(
            ScaleLayer(n_exp),
            nn.Linear(n_exp, 192),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(192, D_EXP),
            nn.GELU(),
        )
        c_path = 9 if self.use_bars else n_path + 1
        self.path_enc = GRUEncoder(c_path, d_model=D_PATH, n_layers=1)
        n_summ = (6 if self.use_bars else 2 * n_path) + n_path
        self.summ_enc = nn.Sequential(nn.Linear(n_summ, D_SUMM), nn.GELU())
        self.tok_proj = nn.Linear(D_EXP + D_PATH + D_SUMM, D_MODEL)
        self.tok_norm = nn.LayerNorm(D_MODEL)

        self.static_head = nn.Sequential(
            nn.Linear(D_MODEL, 128),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(128, 3),
        )
        self.gate = ContextGate(D_MODEL)
        self.mix = nn.ModuleList(
            InducedSetAttention(D_MODEL, n_heads=N_HEADS, n_inducing=N_INDUCING, dropout=float(dropout))
            for _ in range(N_SET_BLOCKS)
        )
        self.ctx_norm = nn.LayerNorm(D_MODEL)
        self.delta_head = nn.Sequential(nn.Linear(D_MODEL, 128), nn.GELU(), nn.Linear(128, 3))
        nn.init.zeros_(self.delta_head[2].weight)
        nn.init.zeros_(self.delta_head[2].bias)
        self._pending: tuple[Tensor, Tensor, Tensor] | None = None

    def _bars_path(self, batch: CrossSectionBatch) -> tuple[Tensor, Tensor]:
        assert batch.bars is not None
        bars = torch.nan_to_num(batch.bars.float(), nan=0.0, posinf=0.0, neginf=0.0)
        n, L = bars.shape[0], bars.shape[1]
        valid = (~batch.bars_mask.bool()).float() if batch.bars_mask is not None else torch.ones(n, L, device=bars.device, dtype=bars.dtype)
        f = torch.nan_to_num(bars_features(bars), nan=0.0, posinf=0.0, neginf=0.0) * valid.unsqueeze(-1)
        pair = torch.cat([valid[:, :1], valid[:, 1:] * valid[:, :-1]], dim=1)
        r = f[..., 5] * pair
        feats = [r[:, -min(k, L) :].sum(dim=1) for k in (5, 10, 21, L)]
        nv = pair.sum(dim=1).clamp(min=1.0)
        feats.append(torch.sqrt((r * r).sum(dim=1) / nv + 1e-8))
        v5 = valid[:, -min(5, L) :]
        feats.append((f[:, -min(5, L) :, 7] * v5).sum(dim=1) / v5.sum(dim=1).clamp(min=1.0))
        summ = xs_standardize(torch.stack(feats, dim=-1)).clamp(-5.0, 5.0)
        fz = (xs_standardize(f) * valid.unsqueeze(-1)).clamp(-5.0, 5.0)
        path_in = torch.cat([fz, (1.0 - valid).unsqueeze(-1)], dim=-1)
        return self.path_enc(torch.nan_to_num(path_in)), torch.nan_to_num(summ)

    def _snapshot_fallback_path(self, xp: Tensor) -> tuple[Tensor, Tensor]:
        seq = xp.unsqueeze(1).clamp(-5.0, 5.0)
        path_in = torch.cat([seq, torch.zeros(seq.shape[0], 1, 1, device=xp.device, dtype=xp.dtype)], dim=-1)
        p = self.path_enc(path_in)
        summ = xs_standardize(torch.cat([xp, xp], dim=-1)).clamp(-5.0, 5.0)
        return p, torch.nan_to_num(summ)

    def forward(self, batch: CrossSectionBatch) -> Tensor:
        x = torch.nan_to_num(batch.x.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-8.0, 8.0)
        xe = x[:, self.exp_idx]
        xp = x[:, self.path_idx]
        e = self.exp_enc(xe)
        if self.use_bars and batch.bars is not None:
            p, summ = self._bars_path(batch)
        else:
            p, summ = self._snapshot_fallback_path(xp)

        need = self.summ_enc[0].in_features - xp.shape[-1]
        if summ.shape[-1] != need:
            summ = summ[:, :need]
            if summ.shape[-1] < need:
                summ = torch.cat([summ, summ.new_zeros(summ.shape[0], need - summ.shape[-1])], dim=-1)

        s = self.summ_enc(torch.cat([summ, xp], dim=-1))
        tok = self.tok_norm(self.tok_proj(torch.cat([e, p, s], dim=-1)))

        static = self.static_head(tok)
        h = self.gate(tok)
        for block in self.mix:
            h = block(h)
        delta = self.delta_head(self.ctx_norm(h))
        full = static + delta
        scores = full[:, 0]
        self._pending = (scores, full, static) if torch.is_grad_enabled() else None
        return scores

    def _pop_heads(self, scores: Tensor) -> tuple[Tensor, Tensor] | None:
        pending, self._pending = self._pending, None
        if pending is not None and pending[0] is scores:
            return pending[1], pending[2]
        return None

    def _pair_loss(self, full: Tensor, static: Tensor, batch: CrossSectionBatch) -> Tensor:
        assert batch.target is not None
        w_base = batch.weight
        aux = batch.aux_targets or {}
        masks = batch.aux_target_masks or {}
        specs = [(0, batch.target, None)]
        for j, name in enumerate(AUX_NAMES, start=1):
            if name in aux and aux[name] is not None:
                specs.append((j, aux[name], masks.get(name)))

        total = full.sum() * 0.0
        for j, y_raw, missing in specs:
            sf, ss = full[:, j], static[:, j]
            m = torch.isfinite(y_raw) & torch.isfinite(sf) & torch.isfinite(ss)
            if missing is not None:
                m = m & (~missing.bool())
            if w_base is not None:
                m = m & torch.isfinite(w_base)
            if int(m.sum()) < MIN_VALID:
                continue
            y = torch.nan_to_num(rank_gauss(y_raw[m].float()), nan=0.0)
            w = 1.0 + TAIL_ALPHA * (y * y).clamp(max=6.0)
            if w_base is not None:
                w = w * w_base[m].float().clamp(min=0.0)
            lf = rank_ic_loss(sf[m], y, tau=SOFT_RANK_TAU, weight=w) + MSE_ANCHOR * mse_loss(sf[m], y, w)
            ls = rank_ic_loss(ss[m], y, tau=SOFT_RANK_TAU, weight=w) + MSE_ANCHOR * mse_loss(ss[m], y, w)
            total = total + HEAD_WEIGHTS[j] * (lf + STATIC_LOSS_WEIGHT * ls)
        return total

    def compute_loss(self, scores: Tensor, batch: CrossSectionBatch) -> Tensor:
        assert batch.target is not None
        got = self._pop_heads(scores)
        if got is None:
            return _tail_rank_term(scores, batch.target, None, batch.weight)
        full, static = got
        return self._pair_loss(full, static, batch)
