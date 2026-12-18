"""Point and quantile baselines. Fit arguments are stage-specific supervised rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class PersistenceNaive:
    def predict(self, y_causal: np.ndarray, origin_indices: np.ndarray, horizon: int) -> np.ndarray:
        if horizon < 1 or np.any(origin_indices < 0):
            raise ValueError("Invalid horizon or origin")
        return y_causal[origin_indices]


class SeasonalNaive24:
    def predict(self, y_causal: np.ndarray, origin_indices: np.ndarray, horizon: int) -> np.ndarray:
        indices = np.asarray(origin_indices) - (-horizon % 24)
        if horizon < 1 or np.any(indices < 0):
            raise ValueError("Invalid horizon or insufficient seasonal history")
        return y_causal[indices]


class RidgeForecaster:
    def __init__(self, alpha: float = 1.0) -> None:
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> RidgeForecaster:
        valid = np.isfinite(y_train)
        self.model.fit(X_train[valid], y_train[valid])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class LightGBMForecaster:
    def __init__(self, early_stopping_rounds: int = 30, **params) -> None:
        from lightgbm import LGBMRegressor

        self.rounds = early_stopping_rounds
        defaults = dict(n_estimators=600, learning_rate=0.04, random_state=42, verbosity=-1)
        merged = defaults | params
        if float(merged.get("subsample", 1.0)) < 1.0 and int(merged.get("subsample_freq", 0)) == 0:
            merged["subsample_freq"] = 1
        self.model = LGBMRegressor(**merged)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray) -> LightGBMForecaster:
        from lightgbm import early_stopping

        train, val = np.isfinite(y_train), np.isfinite(y_val)
        self.model.fit(X_train[train], y_train[train], eval_set=[(X_val[val], y_val[val])],
                       callbacks=[early_stopping(self.rounds, verbose=False)])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class QuantileLightGBMForecaster:
    def __init__(self, alpha: float = 0.1, sigma_min: float = 1e-6, **params) -> None:
        if not 0 < alpha < 1 or sigma_min <= 0:
            raise ValueError("Require alpha in (0, 1) and positive sigma_min")
        self.sigma_min = sigma_min
        self.low, self.high = alpha / 2, 1 - alpha / 2
        # Keep the scale definition fixed in the alpha sensitivity runs.
        levels = sorted({0.05, 0.50, 0.95, self.low, self.high})
        self.models = {q: LightGBMForecaster(objective="quantile", alpha=q, **params)
                       for q in levels}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray,
            y_val: np.ndarray) -> QuantileLightGBMForecaster:
        for model in self.models.values():
            model.fit(X_train, y_train, X_val, y_val)
        return self

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        raw = {q: m.predict(X) for q, m in self.models.items()}
        # Compute fixed scale strictly from (0.05, 0.50, 0.95) so alpha sensitivity never perturbs sigma_hat.
        scale_ord = np.sort([raw[0.05], raw[0.50], raw[0.95]], axis=0)
        sigma_hat = np.maximum(scale_ord[2] - scale_ord[0], self.sigma_min)
        # Independently resolve quantile crossing for the requested (low, 0.50, high) interval.
        iv_ord = np.sort([raw[self.low], raw[0.50], raw[self.high]], axis=0)
        return dict(q_low=iv_ord[0], q_med=iv_ord[1], q_high=iv_ord[2], sigma_hat=sigma_hat)

    def ewma_scale(self, residuals: np.ndarray, horizon: int, span: int = 72) -> np.ndarray:
        """Fallback for origins without quantile forecasts, using only released errors."""
        if horizon < 1:
            raise ValueError("Expected a positive horizon")
        std = pd.Series(residuals).shift(horizon).ewm(span=span).std()
        return std.fillna(self.sigma_min).clip(lower=self.sigma_min).to_numpy()
