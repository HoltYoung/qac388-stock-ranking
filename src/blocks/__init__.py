"""Pure-PyTorch building blocks for tabular, temporal, and cross-sectional stock ranking models."""
from .attention import ContextGate, InducedSetAttention, SetAttention, xs_pool, xs_standardize
from .losses import ic_loss, listnet_loss, mse_loss, rank_gauss, rank_ic_loss, soft_rank
from .paths import BAR_FEATURE_NAMES, Conv1dEncoder, GRUEncoder, bars_features, normalise_bar_windows
from .tabular import MLP, BatchEnsembleLinear, PLREmbedding, ScaleLayer, TabM

__all__ = [
    "BAR_FEATURE_NAMES",
    "BatchEnsembleLinear",
    "ContextGate",
    "Conv1dEncoder",
    "GRUEncoder",
    "InducedSetAttention",
    "MLP",
    "PLREmbedding",
    "ScaleLayer",
    "SetAttention",
    "TabM",
    "bars_features",
    "ic_loss",
    "listnet_loss",
    "mse_loss",
    "normalise_bar_windows",
    "rank_gauss",
    "rank_ic_loss",
    "soft_rank",
    "xs_pool",
    "xs_standardize",
]
