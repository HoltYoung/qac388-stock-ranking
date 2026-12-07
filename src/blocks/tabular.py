"""Pure-PyTorch tabular building blocks: feature scaling, PLR numeric embeddings, BatchEnsemble / TabM, and MLP.

Every module operates row-wise on a single day's cross-section of stocks.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


def make_activation(name: str) -> nn.Module:
    try:
        return _ACTIVATIONS[name]()
    except KeyError:
        raise ValueError(f"Unknown activation {name!r}; choose from {sorted(_ACTIVATIONS)}") from None


def _rsqrt_uniform_(t: Tensor, fan_in: int) -> Tensor:
    bound = 1.0 / math.sqrt(max(1, int(fan_in)))
    return nn.init.uniform_(t, -bound, bound)


class ScaleLayer(nn.Module):
    """Per-feature learnable diagonal scale (Holzmuller et al., 2024): ``x * s`` initialized to 1."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = int(n)
        self.weight = nn.Parameter(torch.ones(self.n))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.weight


class PLREmbedding(nn.Module):
    """Periodic Linear-ReLU numeric embeddings (Gorishniy et al., 2022).

    Maps each scalar feature ``x_j`` via ``ReLU(Linear([cos(2*pi*c_j*x_j), sin(2*pi*c_j*x_j)]))``
    with learned frequencies ``c`` of shape ``[n_cols, n_frequencies]``.
    """

    def __init__(
        self,
        n_cols: int,
        n_frequencies: int = 16,
        d_embedding: int = 8,
        sigma: float = 0.1,
        lite: bool = True,
    ) -> None:
        super().__init__()
        self.n_cols = int(n_cols)
        self.n_frequencies = int(n_frequencies)
        self.d_embedding = int(d_embedding)
        self.lite = bool(lite)
        self.flat_dim = self.n_cols * self.d_embedding
        self.frequencies = nn.Parameter(torch.randn(self.n_cols, self.n_frequencies) * float(sigma))
        d2 = 2 * self.n_frequencies
        if self.lite:
            self.linear = nn.Linear(d2, self.d_embedding)
        else:
            self.weight = nn.Parameter(_rsqrt_uniform_(torch.empty(self.n_cols, d2, self.d_embedding), d2))
            self.bias = nn.Parameter(_rsqrt_uniform_(torch.empty(self.n_cols, self.d_embedding), d2))

    def forward(self, x: Tensor) -> Tensor:
        v = (2.0 * math.pi) * x.unsqueeze(-1) * self.frequencies
        v = torch.cat([torch.cos(v), torch.sin(v)], dim=-1)
        if self.lite:
            e = self.linear(v)
        else:
            e = torch.einsum("...cf,cfd->...cd", v, self.weight) + self.bias
        return torch.relu(e)

    def forward_flat(self, x: Tensor) -> Tensor:
        return self.forward(x).flatten(-2)


class BatchEnsembleLinear(nn.Module):
    """BatchEnsemble linear layer (Wen et al., 2020): shared weight ``W`` with rank-1 per-member adapters.

    Input ``[k, n, d_in]`` -> output ``[k, n, d_out]`` where ``k`` is the ensemble size.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        k: int,
        *,
        r_init: str = "ones",
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.d_in, self.d_out, self.k = int(d_in), int(d_out), int(k)
        if r_init not in ("ones", "random-signs", "normal"):
            raise ValueError(f"r_init must be 'ones', 'random-signs', or 'normal', got {r_init!r}")
        self.weight = nn.Parameter(_rsqrt_uniform_(torch.empty(self.d_out, self.d_in), self.d_in))
        if r_init == "random-signs":
            r = torch.bernoulli(torch.full((self.k, self.d_in), 0.5)) * 2.0 - 1.0
        elif r_init == "normal":
            r = torch.randn(self.k, self.d_in)
        else:
            r = torch.ones(self.k, self.d_in)
        self.r = nn.Parameter(r)
        self.s = nn.Parameter(torch.ones(self.k, self.d_out))
        if bias:
            b = _rsqrt_uniform_(torch.empty(self.d_out), self.d_in)
            self.bias = nn.Parameter(b.unsqueeze(0).repeat(self.k, 1))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 3 or x.shape[0] != self.k:
            raise ValueError(f"BatchEnsembleLinear expects [k={self.k}, n, d_in], got {tuple(x.shape)}")
        y = (x * self.r.unsqueeze(1)) @ self.weight.t()
        y = y * self.s.unsqueeze(1)
        if self.bias is not None:
            y = y + self.bias.unsqueeze(1)
        return y


class TabM(nn.Module):
    """TabM (Gorishniy et al., 2025): ``k`` weight-sharing BatchEnsemble MLP members in one module."""

    def __init__(
        self,
        d_in: int,
        d_out: int = 1,
        d_hidden: int = 256,
        n_blocks: int = 3,
        k: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_blocks < 1:
            raise ValueError("TabM requires n_blocks >= 1")
        self.d_in, self.d_out, self.k = int(d_in), int(d_out), int(k)
        dims = [self.d_in] + [int(d_hidden)] * int(n_blocks)
        self.layers = nn.ModuleList(
            BatchEnsembleLinear(dims[i], dims[i + 1], self.k, r_init="random-signs" if i == 0 else "ones")
            for i in range(int(n_blocks))
        )
        self.act = nn.ReLU()
        self.drop = nn.Dropout(float(dropout))
        self.head_weight = nn.Parameter(_rsqrt_uniform_(torch.empty(self.k, dims[-1], self.d_out), dims[-1]))
        self.head_bias = nn.Parameter(_rsqrt_uniform_(torch.empty(self.k, 1, self.d_out), dims[-1]))

    def forward_members(self, x: Tensor) -> Tensor:
        h = x.unsqueeze(0).expand(self.k, *x.shape)
        for layer in self.layers:
            h = self.drop(self.act(layer(h)))
        return torch.bmm(h, self.head_weight) + self.head_bias

    def forward(self, x: Tensor) -> Tensor:
        y = self.forward_members(x).mean(dim=0)
        return y.squeeze(-1) if self.d_out == 1 else y


class MLP(nn.Module):
    """Constant-width multilayer perceptron block."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        n_layers: int = 2,
        dropout: float = 0.0,
        act: str = "gelu",
    ) -> None:
        super().__init__()
        mods: list[nn.Module] = []
        d = int(d_in)
        for _ in range(int(n_layers)):
            mods += [nn.Linear(d, int(d_hidden)), make_activation(act), nn.Dropout(float(dropout))]
            d = int(d_hidden)
        mods.append(nn.Linear(d, int(d_out)))
        self.net = nn.Sequential(*mods)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
