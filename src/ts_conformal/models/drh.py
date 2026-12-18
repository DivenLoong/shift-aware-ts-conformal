"""Expanding-origin base predictions and validation-tuned hybrid forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ts_conformal.data.preprocessing import (
    CausalFeatureBuilder, Neighbors, build_sequence_windows, fit_transform_seq_scaler,
)
from ts_conformal.data.splits import make_expanding_oof_folds, supervised_origin_indices
from ts_conformal.models.baselines import LightGBMForecaster
from ts_conformal.models.dlinear import fit_dlinear, predict_dlinear
from ts_conformal.models.patchtst import fit_patchtst, predict_patchtst


def generate_strict_causal_oof(
    df: pd.DataFrame, train_end: int, horizon: int, lookback: int, feature_kwargs: dict,
    neighbor_dfs: Neighbors | None = None, base_model: str = "dlinear",
    n_folds: int = 3, min_train_frac: float = 0.45, inner_val_frac: float = 0.15,
    seed: int = 42, device: str | None = None, **training,
) -> np.ndarray:
    """Return predictions indexed by training origin, NaN outside supervised OOF rows."""
    fit, predict = {"dlinear": (fit_dlinear, predict_dlinear),
                    "patchtst": (fit_patchtst, predict_patchtst)}[base_model]
    folds = make_expanding_oof_folds(train_end, horizon, lookback - 1, n_folds,
                                     min_train_frac, inner_val_frac)
    # By default, the sequence window supplies history for each current channel.
    features_spec = dict(lags=(0,), rolling_windows=(), spatial_lags=(0,)) | feature_kwargs
    neighbors = neighbor_dfs or {}
    oof = np.full(train_end, np.nan)
    for fold in folds:
        a, b, c = fold["inner_train_end"], fold["oof_start"], fold["oof_end"]
        builder = CausalFeatureBuilder(**features_spec)
        builder.fit(df.iloc[:a], {k: v.iloc[:a] for k, v in neighbors.items()})
        features = builder.transform(df.iloc[:c], {k: v.iloc[:c] for k, v in neighbors.items()})
        keep_cols = [col for col in features.columns if not (col.startswith("is_missing_") or col.startswith("staleness_"))]
        features = features[keep_cols]
        matrix, scaler = fit_transform_seq_scaler(features.to_numpy(), a)
        target_idx = features.columns.get_loc(builder.target_col)
        center, scale = scaler.mean_[target_idx], scaler.scale_[target_idx]
        target = (df["target_raw"].iloc[:c].to_numpy() - center) / scale

        def stage(start: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            origins = supervised_origin_indices(start, end, horizon, lookback - 1)
            X, y, _ = build_sequence_windows(matrix, target, origins, lookback, horizon)
            return origins, X, y

        _, X_train, y_train = stage(0, a)
        _, X_val, y_val = stage(a, b)
        options = {"target_idx": target_idx, "fusion": features.shape[1] > 1} if base_model == "patchtst" else {}
        model = fit(X_train, y_train, X_val, y_val, horizon=horizon, seed=seed,
                    device=device, **options, **training)
        origins, X_oof, _ = stage(b, c)
        oof[origins] = predict(model, X_oof).ravel() * scale + center
    return oof


def _mae_weight(error: np.ndarray, correction: np.ndarray) -> float:
    """Minimize sum |error - w * correction| via the weighted median of ratios."""
    keep = np.isfinite(error) & np.isfinite(correction)
    if not keep.any():
        raise ValueError("No valid validation rows")
    keep &= correction != 0
    if not keep.any():
        return 0.0
    ratio = error[keep] / correction[keep]
    order = np.argsort(ratio)
    cumulative = np.cumsum(np.abs(correction[keep])[order])
    median = ratio[order[np.searchsorted(cumulative, cumulative[-1] / 2)]]
    return float(np.clip(median, 0, 1))


class SimpleBlendForecaster:
    def fit(self, y_val: np.ndarray, base_val: np.ndarray, other_val: np.ndarray
            ) -> SimpleBlendForecaster:
        self.w = _mae_weight(y_val - base_val, other_val - base_val)
        return self

    def predict(self, base_pred: np.ndarray, other_pred: np.ndarray) -> np.ndarray:
        return base_pred + self.w * (other_pred - base_pred)


class StackingForecaster:
    def __init__(self, **params) -> None:
        self.model = LightGBMForecaster(**params)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, base_oof_pred: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray, base_val: np.ndarray) -> StackingForecaster:
        train, val = np.isfinite(base_oof_pred), np.isfinite(base_val)
        self.model.fit(np.column_stack((X_train[train], base_oof_pred[train])), y_train[train],
                       np.column_stack((X_val[val], base_val[val])), y_val[val])
        return self

    def predict(self, X: np.ndarray, base_pred: np.ndarray) -> np.ndarray:
        return self.model.predict(np.column_stack((X, base_pred)))


class DRHForecaster:
    def __init__(self, **params) -> None:
        self.model = LightGBMForecaster(**params)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, base_oof_pred: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray, base_val: np.ndarray) -> DRHForecaster:
        train = np.isfinite(base_oof_pred) & np.isfinite(y_train)
        val = np.isfinite(base_val) & np.isfinite(y_val)
        resid_val = y_val[val] - base_val[val]
        self.model.fit(X_train[train], y_train[train] - base_oof_pred[train], X_val[val], resid_val)
        self.lambda_star = _mae_weight(resid_val, self.model.predict(X_val[val]))
        return self

    def predict(self, X: np.ndarray, base_pred: np.ndarray) -> np.ndarray:
        return base_pred + self.lambda_star * self.model.predict(X)
