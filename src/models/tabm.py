"""Age-Banded TabM (Gorishniy et al., 2025) with per-band PLR embeddings and multi-horizon heads.

Features are grouped into three information-age bands (fast, medium, slow). Each band receives its
own Periodic Linear-ReLU (PLR) embedding, learned per-column missing-value embedding, and projection
tower before entering a shared 16-member BatchEnsemble TabM trunk with multi-horizon (10d/5d/21d) heads.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from src.blocks import PLREmbedding, ScaleLayer, TabM, ic_loss, mse_loss, xs_standardize
from src.types import CrossSectionBatch, ModelSpec

BANDS = ("fast", "medium", "slow")
X_CLIP = 6.0
N_FREQ = 16
D_EMB = 8
PLR_SIGMA = 0.1
D_GROUP = 96
D_HIDDEN = 256
N_BLOCKS = 3
K_MEMBERS = 16
DROPOUT = 0.15

PRIMARY_LOSS_WEIGHT = 1.0
AUX_LOSS_WEIGHTS = {"target_5d": 0.4, "target_21d": 0.4}
MSE_WEIGHT = 0.3
BLEND_WEIGHTS = {"target_10d": 0.7, "target_5d": 0.1, "target_21d": 0.2}
MIN_VALID = 20


class AgeBandTabM(nn.Module):
    """Multi-band PLR + 16-member BatchEnsemble TabM with multi-horizon ranking heads."""

    def __init__(self, spec: ModelSpec, dropout: float = DROPOUT) -> None:
        super().__init__()
        n = int(spec.n_columns)
        groups: list[list[int]] = []
        if spec.groups:
            names = [b for b in BANDS if b in spec.groups] + sorted(g for g in spec.groups if g not in BANDS)
            covered: set[int] = set()
            for g in names:
                idx = [int(i) for i in spec.groups[g] if int(i) not in covered and 0 <= int(i) < n]
                covered.update(idx)
                if idx:
                    groups.append(idx)
            rest = [i for i in range(n) if i not in covered]
            if rest:
                groups.append(rest)
        else:
            # Equal three-way split when explicit age-band metadata is not supplied
            third = max(1, n // 3)
            g1 = list(range(0, min(third, n)))
            g2 = list(range(len(g1), min(2 * third, n)))
            g3 = list(range(len(g1) + len(g2), n))
            groups = [g for g in (g1, g2, g3) if g]

        self.sizes = [len(g) for g in groups]
        self.register_buffer("col_order", torch.tensor([i for g in groups for i in g], dtype=torch.long))
        self.scale = ScaleLayer(n)
        self.embeds = nn.ModuleList(
            PLREmbedding(s, n_frequencies=N_FREQ, d_embedding=D_EMB, sigma=PLR_SIGMA, lite=True)
            for s in self.sizes
        )
        self.missing = nn.ParameterList(nn.Parameter(torch.zeros(s, D_EMB)) for s in self.sizes)
        self.towers = nn.ModuleList(
            nn.Sequential(nn.Linear(s * D_EMB, D_GROUP), nn.LayerNorm(D_GROUP), nn.GELU())
            for s in self.sizes
        )

        self.target_names = list(spec.targets) if spec.targets else ["target_10d"]
        self.n_heads = len(self.target_names)
        self.trunk = TabM(
            D_GROUP * len(self.sizes),
            d_out=self.n_heads,
            d_hidden=D_HIDDEN,
            n_blocks=N_BLOCKS,
            k=K_MEMBERS,
            dropout=float(dropout),
        )
        blend = [BLEND_WEIGHTS.get(t, 0.0) for t in self.target_names]
        if blend[0] <= 0.0:
            blend[0] = BLEND_WEIGHTS["target_10d"]
        total = sum(blend)
        self.register_buffer("blend", torch.tensor([b / total for b in blend], dtype=torch.float32))
        self._pending: tuple[Tensor, Tensor] | None = None

    def forward(self, batch: CrossSectionBatch) -> Tensor:
        x = torch.nan_to_num(batch.x.float(), nan=0.0, posinf=X_CLIP, neginf=-X_CLIP).clamp(-X_CLIP, X_CLIP)
        m = batch.mask.bool() if batch.mask is not None else torch.zeros_like(x, dtype=torch.bool)
        x = self.scale(x)[:, self.col_order]
        m = m[:, self.col_order]

        parts = []
        for emb, miss, tower, xg, mg in zip(
            self.embeds,
            self.missing,
            self.towers,
            x.split(self.sizes, dim=1),
            m.split(self.sizes, dim=1),
        ):
            e = emb(xg)
            e = torch.where(mg.unsqueeze(-1), miss, e)
            parts.append(tower(e.flatten(1)))

        h = torch.cat(parts, dim=-1)
        members = self.trunk.forward_members(h)  # [k, n, n_heads]
        head_mean = members.mean(dim=0)          # [n, n_heads]
        scores = xs_standardize(head_mean) @ self.blend
        self._pending = (scores, members) if torch.is_grad_enabled() else None
        return scores

    def _pop_members(self, scores: Tensor) -> Tensor | None:
        pending, self._pending = self._pending, None
        if pending is not None and pending[0] is scores:
            return pending[1]
        return None

    @staticmethod
    def _target(batch: CrossSectionBatch, name: str, primary: bool) -> tuple[Tensor | None, Tensor | None]:
        if primary:
            y, missing = batch.target, None
        else:
            if not batch.aux_targets or name not in batch.aux_targets:
                return None, None
            y = batch.aux_targets[name]
            missing = batch.aux_target_masks.get(name) if batch.aux_target_masks else None
        if y is None:
            return None, None
        y = y.float()
        valid = torch.isfinite(y)
        if missing is not None:
            valid = valid & ~missing.bool()
        return y, valid

    def compute_loss(self, scores: Tensor, batch: CrossSectionBatch) -> Tensor:
        members = self._pop_members(scores)
        w_all = batch.weight.float() if batch.weight is not None else None
        if members is None:
            y, valid = self._target(batch, self.target_names[0], True)
            if y is None or int(valid.sum()) < 2:
                return scores.sum() * 0.0
            w = w_all[valid] if w_all is not None else None
            return ic_loss(scores[valid], y[valid], w)

        total = scores.sum() * 0.0
        for j, name in enumerate(self.target_names):
            primary = j == 0
            y, valid = self._target(batch, name, primary)
            if y is None or int(valid.sum()) < MIN_VALID:
                continue
            weight = PRIMARY_LOSS_WEIGHT if primary else AUX_LOSS_WEIGHTS.get(name, 0.4)
            yv = y[valid]
            wv = w_all[valid] if w_all is not None else None
            mj = members[:, valid, j]  # [k, n_valid]
            if wv is None:
                ds = mj - mj.mean(dim=1, keepdim=True)
                dy = yv - yv.mean()
                cov = (ds * dy.unsqueeze(0)).mean(dim=1)
                ic = -(cov * torch.rsqrt((ds * ds).mean(dim=1) + 1e-8) * torch.rsqrt((dy * dy).mean() + 1e-8)).mean()
                mse = (mj - yv.unsqueeze(0)).pow(2).mean()
            else:
                ic = torch.stack([ic_loss(mj[i], yv, wv) for i in range(mj.shape[0])]).mean()
                mse = torch.stack([mse_loss(mj[i], yv, wv) for i in range(mj.shape[0])]).mean()
            total = total + weight * (ic + MSE_WEIGHT * mse)
        return total
