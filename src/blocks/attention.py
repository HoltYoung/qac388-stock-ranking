"""Pure-PyTorch cross-sectional attention blocks (Lee et al., 2019).

All operations along dim 0 mix only same-day stocks and are permutation-equivariant.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def xs_standardize(h: Tensor, eps: float = 1e-6) -> Tensor:
    """Cross-sectional z-score across stocks on the same trading day."""
    mu = h.mean(dim=0, keepdim=True)
    d = h - mu
    return d * torch.rsqrt(d.pow(2).mean(dim=0, keepdim=True) + eps)


def xs_pool(h: Tensor, eps: float = 1e-6) -> Tensor:
    """Permutation-invariant cross-sectional summary: mean concatenated with standard deviation."""
    mu = h.mean(dim=0)
    sd = torch.sqrt((h - mu).pow(2).mean(dim=0) + eps)
    return torch.cat([mu, sd], dim=-1)


class _MultiHead(nn.Module):
    """Multi-head scaled dot-product attention over sets."""

    def __init__(self, d: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d % n_heads:
            raise ValueError(f"d={d} must be divisible by n_heads={n_heads}")
        self.h, self.dh, self.dropout = int(n_heads), d // n_heads, float(dropout)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def _split(self, t: Tensor) -> Tensor:
        return t.reshape(t.shape[0], self.h, self.dh).transpose(0, 1).unsqueeze(0)

    def forward(self, q_in: Tensor, kv_in: Tensor) -> Tensor:
        k, v = self.kv(kv_in).chunk(2, dim=-1)
        y = F.scaled_dot_product_attention(
            self._split(self.q(q_in)),
            self._split(k),
            self._split(v),
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.o(y.squeeze(0).transpose(0, 1).reshape(q_in.shape[0], -1))


def _ffn(d: int, mult: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(mult * d, d))


class SetAttention(nn.Module):
    """Pre-LN full self-attention block over the cross-section of stocks."""

    def __init__(self, d: int, n_heads: int = 4, dropout: float = 0.0, ff_mult: int = 2) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = _MultiHead(d, n_heads, dropout)
        self.ffn = _ffn(d, int(ff_mult), float(dropout))

    def forward(self, h: Tensor) -> Tensor:
        z = self.ln1(h)
        h = h + self.attn(z, z)
        return h + self.ffn(self.ln2(h))


class _MAB(nn.Module):
    """Pre-LN multihead attention block MAB(Q, X) from the Set Transformer."""

    def __init__(self, d: int, n_heads: int, dropout: float, ff_mult: int) -> None:
        super().__init__()
        self.ln_q, self.ln_kv, self.ln_f = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = _MultiHead(d, n_heads, dropout)
        self.ffn = _ffn(d, ff_mult, dropout)

    def forward(self, q: Tensor, x: Tensor) -> Tensor:
        q = q + self.attn(self.ln_q(q), self.ln_kv(x))
        return q + self.ffn(self.ln_f(q))


class InducedSetAttention(nn.Module):
    """Induced Set Attention Block (ISAB; Lee et al., 2019).

    Compresses an N-stock cross-section through ``n_inducing`` learned inducing points
    in O(N * m) time while remaining permutation-equivariant across stocks.
    """

    def __init__(
        self,
        d: int,
        n_heads: int = 4,
        n_inducing: int = 32,
        dropout: float = 0.0,
        ff_mult: int = 2,
    ) -> None:
        super().__init__()
        self.inducing = nn.Parameter(torch.randn(int(n_inducing), d) / math.sqrt(d))
        self.mab_summary = _MAB(d, n_heads, float(dropout), int(ff_mult))
        self.mab_read = _MAB(d, n_heads, float(dropout), int(ff_mult))

    def forward(self, h: Tensor) -> Tensor:
        summary = self.mab_summary(self.inducing, h)
        return self.mab_read(h, summary)


class ContextGate(nn.Module):
    """Market-state feature gate conditioned on cross-sectional mean and standard deviation.

    Computes ``g = 2 * sigmoid(MLP(asinh(xs_pool(x))))`` in ``(0, 2)``, initialized near 1.0,
    and rescales each feature channel uniformly across all stocks on the same trading day.
    """

    def __init__(self, d_in: int, d_ctx: int | None = None) -> None:
        super().__init__()
        d_ctx = int(d_ctx) if d_ctx is not None else min(64, max(8, int(d_in)))
        self.ctx = nn.Sequential(nn.Linear(2 * int(d_in), d_ctx), nn.GELU(), nn.Linear(d_ctx, int(d_in)))
        nn.init.normal_(self.ctx[2].weight, std=0.01)
        nn.init.zeros_(self.ctx[2].bias)

    def forward(self, x: Tensor) -> Tensor:
        gate = 2.0 * torch.sigmoid(self.ctx(torch.asinh(xs_pool(x))))
        return x * gate
