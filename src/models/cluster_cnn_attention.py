"""Co-Movement Cluster 1D-CNN + Induced Set Attention network with target-decomposition heads.

Encodes both tabular cross-sectional snapshots (via ScaleLayer + PLR embeddings) and 48-session
causal OHLCV price/volume paths (via a 3-layer residual 1D-CNN). Builds a dynamic within-date
peer graph from pairwise demeaned return correlations (top-24 peers, learned softmax temperature),
applies a market-state ContextGate and two [CoMoveBlock + InducedSetAttention] layers, and splits
prediction into three heads: cluster-common, within-cluster residual, and plain full return.
"""
from __future__ import annotations

import math
from collections import deque

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.blocks import (
    MLP,
    ContextGate,
    Conv1dEncoder,
    InducedSetAttention,
    PLREmbedding,
    ScaleLayer,
    bars_features,
    ic_loss,
    listnet_loss,
    rank_gauss,
    rank_ic_loss,
    xs_pool,
    xs_standardize,
)
from src.types import CrossSectionBatch, ModelSpec

MIN_VALID_STEPS = 10
RET_CHANNEL = 5
D = 96
D_BAR = 32
PLR_D = 8
N_HEADS = 4
N_INDUCING = 16
N_LAYERS = 2
TOP_K = 24
TAU_INIT = 0.1
TAU_MIN = 0.02
TAU_MAX = 1.0
COMBO_INIT = (1.0, 0.5, 1.0)
PENDING_MAX = 8

W_PLAIN = 1.0
W_PLAIN_LISTNET = 0.5
W_COMMON = 0.5
W_RESID = 1.0
W_LOCAL = 0.5
W_COMBO = 0.5
LISTNET_T = 1.0
RANK_TAU = 0.1
MIN_ROWS = 10
MIN_PEER_MASS = 0.25


def _unit_paths(path: Tensor, valid: Tensor) -> Tensor:
    n = path.shape[0]
    v = valid.to(path.dtype).unsqueeze(-1)
    p = torch.nan_to_num(path, nan=0.0, posinf=0.0, neginf=0.0) * v
    mk = p.sum(0) / v.sum(0).clamp_min(1.0)
    p = (p - mk) * v
    cnt = v.sum(1).clamp_min(1.0).unsqueeze(1)
    mu = p.sum(1, keepdim=True) / cnt
    dev = (p - mu) * v
    flat = dev.reshape(n, -1)
    z = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    enough = (valid.sum(1) >= MIN_VALID_STEPS).to(z.dtype).unsqueeze(1)
    return z * enough


def _peer_kernel(corr: Tensor, tau: Tensor, k: int) -> tuple[Tensor | None, Tensor | None]:
    n = corr.shape[0]
    kk = min(k, n - 1)
    if kk < 1:
        return None, None
    eye = torch.eye(n, dtype=torch.bool, device=corr.device)
    logits = (corr / tau).masked_fill(eye, float("-inf"))
    top, idx = logits.topk(kk, dim=1)
    return idx, torch.softmax(top, dim=1)


def _peer_pool(h: Tensor, idx: Tensor | None, w: Tensor | None) -> Tensor:
    if idx is None or w is None:
        return torch.zeros_like(h)
    return (w.unsqueeze(-1) * h[idx]).sum(1)


def _sub(w: Tensor | None, m: Tensor) -> Tensor | None:
    return None if w is None else w[m]


def _local_listnet(s: Tensor, yz: Tensor, fy: Tensor, idx: Tensor, wt: Tensor | None) -> Tensor:
    n = s.shape[0]
    nb = torch.cat([torch.arange(n, device=s.device).unsqueeze(1), idx], dim=1)
    valid = fy[nb]
    rows = fy & (valid.sum(1) >= 3)
    if int(rows.sum()) < MIN_ROWS:
        return s.sum() * 0.0
    nb, valid = nb[rows], valid[rows]
    sl = s[nb].masked_fill(~valid, float("-inf"))
    tl = (yz[nb] / LISTNET_T).masked_fill(~valid, float("-inf"))
    q = torch.softmax(tl, dim=1)
    logp = torch.log_softmax(sl, dim=1).masked_fill(~valid, 0.0)
    ce = -(q * logp).sum(1)
    if wt is None:
        return ce.mean()
    ww = torch.nan_to_num(wt[rows], nan=0.0).clamp_min(0.0)
    return (ce * ww).sum() / ww.sum().clamp_min(1e-8)


class CoMoveBlock(nn.Module):
    """Mix each stock with its soft co-movement peer context, then run Induced Set Attention."""

    def __init__(self, d: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.mix = MLP(3 * d, 2 * d, d, n_layers=1, dropout=dropout)
        self.isab = InducedSetAttention(d, n_heads=N_HEADS, n_inducing=N_INDUCING, dropout=0.0)

    def forward(self, h: Tensor, idx: Tensor | None, w: Tensor | None) -> Tensor:
        hn = self.norm(h)
        c = _peer_pool(hn, idx, w)
        h = h + self.mix(torch.cat([hn, c, hn - c], dim=-1))
        return self.isab(h)


class ClusterCNNAttentionNet(nn.Module):
    """Co-Movement Cluster 1D-CNN + Set Attention architecture with target-decomposition heads."""

    def __init__(self, spec: ModelSpec, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_cols = int(spec.n_columns)
        self.use_bars = bool(spec.raw_bars) and int(spec.raw_bars_lookback) > 0
        d_in = 0
        if self.n_cols > 0:
            self.x_enc = nn.Sequential(ScaleLayer(self.n_cols))
            self.plr = PLREmbedding(self.n_cols, n_frequencies=16, d_embedding=PLR_D, sigma=0.1, lite=True)
            self.x_proj = nn.Sequential(nn.Linear(self.n_cols * PLR_D, D), nn.GELU())
            d_in += D
        if self.use_bars:
            self.bar_enc = Conv1dEncoder(8, d_model=D_BAR, n_layers=3, kernel_size=5, dropout=dropout)
            d_in += D_BAR
        self.inp = nn.Sequential(nn.Linear(max(d_in, 1), D), nn.GELU())
        self.gate = ContextGate(D)
        self.blocks = nn.ModuleList(CoMoveBlock(D, dropout=dropout) for _ in range(N_LAYERS))
        self.norm = nn.LayerNorm(D)
        self.mkt = nn.Sequential(nn.Linear(2 * D, D), nn.GELU())
        self.head_common = MLP(2 * D, D, 1, n_layers=1, dropout=dropout)
        self.head_resid = MLP(2 * D, D, 1, n_layers=1, dropout=dropout)
        self.head_plain = MLP(2 * D, D, 1, n_layers=1, dropout=dropout)
        self.log_tau = nn.Parameter(torch.tensor(math.log(TAU_INIT)))
        self.combo_raw = nn.Parameter(torch.tensor([math.log(math.expm1(v)) for v in COMBO_INIT]))
        self._pending: deque = deque(maxlen=PENDING_MAX)

    def forward(self, batch: CrossSectionBatch) -> Tensor:
        x = torch.nan_to_num(batch.x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        n = x.shape[0]
        parts = []
        if self.n_cols > 0:
            parts.append(self.x_proj(self.plr.forward_flat(self.x_enc(x))))

        path_z = None
        if self.use_bars and batch.bars is not None:
            bars = torch.nan_to_num(batch.bars.float(), nan=0.0, posinf=0.0, neginf=0.0)
            L = bars.shape[1]
            valid = ~batch.bars_mask.bool() if batch.bars_mask is not None else torch.ones(n, L, dtype=torch.bool, device=x.device)
            feats = torch.nan_to_num(bars_features(bars), nan=0.0, posinf=0.0, neginf=0.0)
            feats = feats * valid.unsqueeze(-1).to(feats.dtype)
            valid_ret = torch.zeros_like(valid)
            valid_ret[:, 1:] = valid[:, 1:] & valid[:, :-1]
            with torch.no_grad():
                path_z = _unit_paths(feats[..., RET_CHANNEL : RET_CHANNEL + 1], valid_ret)
            enc_in = xs_standardize(feats) * valid.unsqueeze(-1).to(feats.dtype)
            parts.append(self.bar_enc(enc_in))

        h = self.inp(torch.cat(parts, dim=-1)) if parts else self.inp(torch.zeros(n, 1, device=x.device, dtype=x.dtype))
        if path_z is None:
            with torch.no_grad():
                path_z = F.normalize(x - x.mean(0, keepdim=True), dim=1)

        with torch.no_grad():
            corr = (path_z @ path_z.t()).clamp(-1.0, 1.0)
        tau = self.log_tau.clamp(math.log(TAU_MIN), math.log(TAU_MAX)).exp()
        idx, w = _peer_kernel(corr, tau, TOP_K)

        h = self.gate(h)
        for blk in self.blocks:
            h = blk(h, idx, w)
        hn = self.norm(h)
        c = _peer_pool(hn, idx, w)
        mkt = self.mkt(torch.asinh(xs_pool(hn))).unsqueeze(0).expand(n, -1)

        common = self.head_common(torch.cat([c, mkt], dim=-1)).squeeze(-1)
        resid = self.head_resid(torch.cat([hn - c, hn], dim=-1)).squeeze(-1)
        plain = self.head_plain(torch.cat([hn, c], dim=-1)).squeeze(-1)

        zs = torch.stack([xs_standardize(plain), xs_standardize(common), xs_standardize(resid)], dim=1)
        a = F.softplus(self.combo_raw)
        out = zs @ a / a.sum()
        if torch.is_grad_enabled():
            self._pending.append({"scores": out, "plain": plain, "common": common, "resid": resid, "zs": zs, "a": a, "idx": idx, "w": w})
            return out
        return rank_gauss(out)

    def _pop_pending(self, scores: Tensor) -> dict | None:
        items = list(self._pending)
        for i, p in enumerate(items):
            if p["scores"] is scores:
                self._pending = deque(items[i + 1 :], maxlen=PENDING_MAX)
                return p
        return None

    def compute_loss(self, scores: Tensor, batch: CrossSectionBatch) -> Tensor:
        assert batch.target is not None
        y = batch.target.float()
        fy = torch.isfinite(y)
        wt = batch.weight
        pend = self._pop_pending(scores)
        if pend is None:
            if int(fy.sum()) < 3:
                return scores.sum() * 0.0
            return ic_loss(scores[fy], y[fy], _sub(wt, fy))

        yz = torch.where(fy, y, torch.zeros_like(y))
        plain, common, resid = pend["plain"], pend["common"], pend["resid"]
        total = scores.sum() * 0.0
        if int(fy.sum()) >= MIN_ROWS:
            wf = _sub(wt, fy)
            total = total + W_PLAIN * (ic_loss(plain[fy], y[fy], wf) + W_PLAIN_LISTNET * listnet_loss(plain[fy], y[fy], LISTNET_T, wf))
            a = pend["a"]
            combo = pend["zs"].detach() @ a / a.sum()
            total = total + W_COMBO * ic_loss(combo[fy], y[fy], wf)

        idx, w = pend["idx"], pend["w"]
        if idx is not None:
            wd = w.detach()
            wv = wd * fy[idx].to(wd.dtype)
            den = wv.sum(1)
            m = (wv * yz[idx]).sum(1) / den.clamp_min(1e-8)
            vm = den > MIN_PEER_MASS
            if int(vm.sum()) >= MIN_ROWS:
                total = total + W_COMMON * ic_loss(common[vm], m[vm], _sub(wt, vm))
            vr = vm & fy
            if int(vr.sum()) >= MIN_ROWS:
                r = yz - m
                total = total + W_RESID * rank_ic_loss(resid[vr], r[vr], RANK_TAU, _sub(wt, vr))
                total = total + W_LOCAL * _local_listnet(resid, yz, fy, idx, wt)
        return total
