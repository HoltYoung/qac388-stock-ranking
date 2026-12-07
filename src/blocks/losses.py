"""Pure-PyTorch cross-sectional ranking and regression losses."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

_EPS = 1e-8


def _usable(scores: Tensor, target: Tensor, weight: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
    s = scores.reshape(-1)
    y = target.reshape(-1).to(device=s.device, dtype=s.dtype)
    ok = torch.isfinite(y) & torch.isfinite(s)
    if weight is None:
        w = torch.ones_like(s)
    else:
        w = weight.reshape(-1).to(device=s.device, dtype=s.dtype)
        ok = ok & torch.isfinite(w) & (w > 0)
    return s[ok], y[ok], w[ok]


def _zero(scores: Tensor) -> Tensor:
    return scores.sum() * 0.0


def _weighted_pearson(s: Tensor, y: Tensor, w: Tensor) -> Tensor:
    w = w / w.sum()
    ds = s - (w * s).sum()
    dy = y - (w * y).sum()
    cov = (w * ds * dy).sum()
    return cov * torch.rsqrt((w * ds * ds).sum() + _EPS) * torch.rsqrt((w * dy * dy).sum() + _EPS)


def ic_loss(scores: Tensor, target: Tensor, weight: Tensor | None = None) -> Tensor:
    """Negative weighted Pearson correlation within one trading day."""
    s, y, w = _usable(scores, target, weight)
    if s.numel() < 2:
        return _zero(scores)
    return -_weighted_pearson(s, y, w)


def soft_rank(x: Tensor, tau: float = 0.1) -> Tensor:
    """Differentiable pairwise-sigmoid rank approximation normalized by robust MAD scale."""
    x = x.reshape(-1)
    d = x - x.median()
    mad = 1.4826 * d.abs().median()
    sd = torch.sqrt(d.pow(2).mean() + 1e-12)
    z = d / (torch.where(mad > 1e-12, mad, sd) + 1e-8)
    return torch.sigmoid((z.unsqueeze(1) - z.unsqueeze(0)) / float(tau)).sum(dim=1)


def rank_ic_loss(scores: Tensor, target: Tensor, tau: float = 0.1, weight: Tensor | None = None) -> Tensor:
    """Negative weighted correlation between differentiable soft ranks and cross-sectional targets."""
    s, y, w = _usable(scores, target, weight)
    if s.numel() < 2:
        return _zero(scores)
    return -_weighted_pearson(soft_rank(s, tau), y, w)


def mse_loss(scores: Tensor, target: Tensor, weight: Tensor | None = None) -> Tensor:
    """Weighted mean squared error on cross-sectional ranked targets."""
    s, y, w = _usable(scores, target, weight)
    if s.numel() == 0:
        return _zero(scores)
    return (w * (s - y).pow(2)).sum() / w.sum()


def listnet_loss(
    scores: Tensor,
    target: Tensor,
    temperature: float = 1.0,
    weight: Tensor | None = None,
) -> Tensor:
    """Top-one ListNet cross-entropy emphasizing top-ranked stocks within a trading day."""
    s, y, w = _usable(scores, target, weight)
    if s.numel() < 2:
        return _zero(scores)
    q = torch.softmax(y / float(temperature) + torch.log(w), dim=0)
    return -(q * F.log_softmax(s, dim=0)).sum()


@torch.no_grad()
def _rank_gauss_device(x: Tensor) -> Tensor:
    """Host-sync-free 1-D CUDA rank-gauss (bit-identical to the CPU/unique_consecutive path)."""
    ok = torch.isfinite(x)
    sv, order = torch.sort(torch.where(ok, x, torch.full_like(x, float("inf"))), stable=True)
    lo = torch.searchsorted(sv, sv, side="left")
    hi = torch.searchsorted(sv, sv, side="right") - 1
    ranks = torch.empty_like(x)
    ranks[order] = (lo + hi).to(x.dtype) / 2.0
    u = (ranks + 0.5) * (1.0 / ok.sum().to(x.dtype))
    return torch.where(ok, math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0), torch.full_like(x, float("nan")))


@torch.no_grad()
def rank_gauss(x: Tensor) -> Tensor:
    """Cross-sectional rank mapped to standard-normal quantiles (non-finite entries stay NaN)."""
    x = x.detach()
    x = x if x.is_floating_point() else x.float()
    if x.is_cuda and x.dim() == 1:
        return _rank_gauss_device(x)
    out = torch.full_like(x, float("nan"))
    ok = torch.isfinite(x)
    v = x[ok]
    n = v.numel()
    if n == 0:
        return out
    sv, order = torch.sort(v, stable=True)
    _, inverse, counts = torch.unique_consecutive(sv, return_inverse=True, return_counts=True)
    ends = torch.cumsum(counts, 0) - 1
    avg = (ends - counts + 1 + ends).to(v.dtype) / 2.0
    ranks = torch.empty_like(v)
    ranks[order] = avg[inverse]
    u = (ranks + 0.5) / n
    out[ok] = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    return out
