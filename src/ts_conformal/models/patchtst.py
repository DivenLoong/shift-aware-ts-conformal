"""Channel-independent PatchTST with reversible per-window normalization."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ts_conformal.models.dlinear import _fit_sequence, predict_dlinear as predict_patchtst


class PatchTST(nn.Module):
    def __init__(
        self, lookback: int, horizon: int, n_channels: int = 1,
        multivariate_all_channels: bool = False, target_idx: int = 0, fusion: bool = False,
        patch_len: int = 16, stride: int = 8, d_model: int = 64, nhead: int = 4,
        num_layers: int = 2, dim_feedforward: int = 128, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.all_channels, self.target_idx = multivariate_all_channels, target_idx
        n_patches = (lookback + stride - patch_len) // stride + 1
        if n_patches < 1:
            raise ValueError("Padded lookback is shorter than one patch")
        self.proj = nn.Linear(patch_len, d_model)
        self.position = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                           activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.head = nn.Linear(d_model * n_patches, horizon if self.all_channels else 1)
        self.fusion = nn.Linear(n_channels, 1) if fusion and not self.all_channels else None

    def forward(self, x: Tensor) -> Tensor:
        x = x.transpose(1, 2)
        if not self.all_channels and self.fusion is None:
            # Mathematically identical shortcut: avoid computing unused channels when channel-independent.
            x = x[:, self.target_idx : self.target_idx + 1, :]
        batch, channels, _ = x.shape
        mean = x.mean(-1, keepdim=True)
        std = (x.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        padded = F.pad((x - mean) / std, (0, self.stride), mode="replicate")
        patches = padded.unfold(-1, self.patch_len, self.stride).flatten(0, 1)
        encoded = self.encoder(self.proj(patches) + self.position)
        out = self.head(encoded.flatten(1)).reshape(batch, channels, -1) * std + mean
        if self.all_channels:
            return out.transpose(1, 2)
        if self.fusion is not None:
            return self.fusion(out.squeeze(-1))
        return out[:, 0]


def fit_patchtst(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    horizon: int = 1, multivariate_all_channels: bool = False, target_idx: int = 0,
    fusion: bool = False, seed: int = 42, device: str | None = None, **training,
) -> PatchTST:
    torch.manual_seed(seed)
    model = PatchTST(X_train.shape[1], horizon, X_train.shape[2],
                     multivariate_all_channels, target_idx, fusion)
    _fit_sequence(model, X_train, y_train, X_val, y_val, device=device, **training)
    return model
