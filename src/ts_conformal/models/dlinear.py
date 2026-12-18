"""DLinear and shared validation-only training for sequence models."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("Expected a positive odd moving-average kernel")
        self.kernel_size = kernel_size

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        pad = self.kernel_size // 2
        padded = F.pad(x.transpose(1, 2), (pad, pad), mode="replicate")
        trend = F.avg_pool1d(padded, self.kernel_size, stride=1).transpose(1, 2)
        return x - trend, trend


class DLinear(nn.Module):
    def __init__(self, lookback: int, horizon: int, n_channels: int = 1,
                 multivariate_all_channels: bool = False, kernel_size: int = 25) -> None:
        super().__init__()
        self.decomp = SeriesDecomp(kernel_size)
        self.all_channels = multivariate_all_channels
        inputs = lookback if self.all_channels else lookback * n_channels
        outputs = horizon if self.all_channels else 1
        self.trend = nn.Linear(inputs, outputs)
        self.seasonal = nn.Linear(inputs, outputs)

    def forward(self, x: Tensor) -> Tensor:
        seasonal, trend = self.decomp(x)
        if self.all_channels:
            out = self.trend(trend.transpose(1, 2)) + self.seasonal(seasonal.transpose(1, 2))
            return out.transpose(1, 2)
        return self.trend(trend.flatten(1)) + self.seasonal(seasonal.flatten(1))


def _loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    if y.ndim == 1:
        y = y[:, None]
    valid = np.isfinite(y).all(axis=tuple(range(1, y.ndim)))
    if not valid.any():
        raise ValueError("No valid targets in training or validation stage")
    data = TensorDataset(torch.as_tensor(X[valid], dtype=torch.float32),
                         torch.as_tensor(y[valid], dtype=torch.float32))
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle)


def _fit_sequence(
    model: nn.Module, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray,
    y_val: np.ndarray, *, epochs: int = 25, batch_size: int = 128, lr: float = 1e-3,
    patience: int = 5, device: str | None = None,
) -> nn.Module:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train = _loader(X_train, y_train, batch_size, True)
    val = _loader(X_val, y_val, batch_size, False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1, factor=0.5)
    best_loss, stale, best_state = float("inf"), 0, None
    for _ in range(epochs):
        model.train()
        for x, y in train:
            optimizer.zero_grad(set_to_none=True)
            out = model(x.to(device))
            if out.shape != y.shape:
                raise ValueError("Model output and supervised target shapes differ")
            F.mse_loss(out, y.to(device)).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = sum(F.mse_loss(model(x.to(device)), y.to(device), reduction="sum").item()
                       for x, y in val) / val.dataset.tensors[1].numel()
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss")
        scheduler.step(loss)
        if loss < best_loss:
            best_loss, stale, best_state = loss, 0, deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise ValueError("At least one epoch is required")
    model.load_state_dict(best_state)
    return model.eval()


def fit_dlinear(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    horizon: int = 1, multivariate_all_channels: bool = False, seed: int = 42,
    device: str | None = None, **training,
) -> DLinear:
    torch.manual_seed(seed)
    model = DLinear(X_train.shape[1], horizon, X_train.shape[2], multivariate_all_channels)
    _fit_sequence(model, X_train, y_train, X_val, y_val, device=device, **training)
    return model


@torch.inference_mode()
def predict_dlinear(model: nn.Module, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    batches = torch.as_tensor(X, dtype=torch.float32).split(batch_size)
    return torch.cat([model(x.to(device)).cpu() for x in batches]).numpy()
