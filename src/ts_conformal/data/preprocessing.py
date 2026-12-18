"""Hourly data and causal features. Raw targets are never imputed for supervision."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

Neighbors = Mapping[str, pd.DataFrame]
_COMPASS = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()


def load_beijing_station_df(raw_dir: Path, station: str) -> pd.DataFrame:
    path = raw_dir / "beijing_air" / "csv" / f"PRSA_Data_{station}_20130301-20170228.csv"
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.reindex(pd.date_range("2013-03-01", "2017-02-28 23:00", freq="h"))
    return df.assign(target_raw=df["PM2.5"], is_target_valid=df["PM2.5"].notna())


def load_etth1_df(raw_dir: Path, total_used_hours: int = 14400) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "etth1" / "ETTh1.csv", nrows=total_used_hours,
                     index_col="date", parse_dates=["date"])
    return df.assign(target_raw=df["OT"], is_target_valid=df["OT"].notna())


class CausalFeatureBuilder:
    def __init__(
        self, target_col: str, numeric_cols: Sequence[str], wind_dir_col: str | None = None,
        lags: Sequence[int] = (0, 1, 2, 3, 6, 12, 24, 48, 168),
        rolling_windows: Sequence[int] = (6, 24, 72), spatial_lags: Sequence[int] = (0, 1, 3),
        info_level: str = "multi_full",
    ) -> None:
        if info_level not in {"uni_lag", "multi_local", "multi_full", "no_physics", "no_spatial"}:
            raise ValueError(f"Unknown information level {info_level}")
        if any(k < 0 for k in (*lags, *spatial_lags)) or any(w < 1 for w in rolling_windows):
            raise ValueError("Lags must be nonnegative and windows positive")
        self.target_col = target_col
        self.cols = [target_col]
        if info_level != "uni_lag":
            self.cols.extend(c for c in numeric_cols if c != target_col)
        self.physics = info_level not in {"uni_lag", "no_physics"}
        self.spatial = info_level in {"multi_full", "no_physics"}
        self.wind = wind_dir_col if self.physics else None
        self.lags, self.windows, self.spatial_lags = lags, rolling_windows, spatial_lags

    def fit(self, df_train: pd.DataFrame, neighbor_dfs_train: Neighbors | None = None
            ) -> CausalFeatureBuilder:
        medians = df_train[self.cols].median()
        if self.spatial and neighbor_dfs_train:
            for name, df in neighbor_dfs_train.items():
                medians[name] = df[self.target_col].reindex(df_train.index).median()
        if medians.isna().any():
            raise ValueError(f"No training observations for {medians.index[medians.isna()].tolist()}")
        self.medians = medians
        if self.wind:
            modes = df_train[self.wind].mode()
            if modes.empty:
                raise ValueError("No training wind directions")
            self.wind_mode = modes.iloc[0]
        return self

    def transform(self, df_full: pd.DataFrame, neighbor_dfs_full: Neighbors | None = None
                  ) -> pd.DataFrame:
        idx = df_full.index
        features = {}

        def fill(col: str, raw: pd.Series, fallback: float | str) -> pd.Series:
            missing = raw.isna()
            features[f"is_missing_{col}"] = missing
            # Before the first observation, count from the start of the record.
            features[f"staleness_{col}"] = missing.groupby((~missing).cumsum()).cumsum()
            return raw.ffill().fillna(fallback)

        local = {c: fill(c, df_full[c], self.medians[c]) for c in self.cols}
        target = local[self.target_col]
        if self.wind:
            direction = fill(self.wind, df_full[self.wind], self.wind_mode)
            angle = direction.map(dict(zip(_COMPASS, np.arange(16) * np.pi / 8)))
            if angle.isna().any():
                raise ValueError("Invalid compass direction")
            # Meteorological direction denotes where the wind comes from.
            local["wind_u"] = -local["WSPM"] * np.sin(angle)
            local["wind_v"] = -local["WSPM"] * np.cos(angle)
        if self.physics and {"TEMP", "DEWP"} <= local.keys():
            local["temp_dewp_diff"] = local["TEMP"] - local["DEWP"]
        for name, phase, period in (("hour", idx.hour, 24), ("dow", idx.dayofweek, 7),
                                    ("doy", idx.dayofyear - 1, 365.25)):
            angle = 2 * np.pi * phase / period
            features[f"{name}_sin"] = np.sin(angle)
            features[f"{name}_cos"] = np.cos(angle)
        for name, series in local.items():
            for lag in self.lags:
                features[name if lag == 0 else f"{name}_lag{lag}"] = series.shift(
                    lag, fill_value=series.iloc[0]
                )
            for w in self.windows:
                roll = series.rolling(w, min_periods=1)
                features[f"{name}_mean{w}"] = roll.mean()
                features[f"{name}_std{w}"] = roll.std(ddof=0)
                features[f"{name}_range{w}"] = roll.max() - roll.min()
        if self.spatial and neighbor_dfs_full:
            neighbors = []
            for name, df in neighbor_dfs_full.items():
                series = fill(name, df[self.target_col].reindex(idx), self.medians[name])
                neighbors.append(series)
                for lag in self.spatial_lags:
                    features[f"{name}_lag{lag}"] = series.shift(lag, fill_value=self.medians[name])
            features["spatial_mean_diff"] = target - pd.concat(neighbors, axis=1).mean(axis=1)
        return pd.DataFrame(features, index=idx, dtype=np.float32)


def build_sequence_windows(
    causal_matrix: np.ndarray, target_raw: np.ndarray, origin_indices: np.ndarray,
    lookback: int, horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origins = np.asarray(origin_indices, dtype=int)
    if lookback < 1 or horizon < 1 or (origins < lookback - 1).any() or (
        origins + horizon >= len(target_raw)
    ).any():
        raise ValueError("Window or target outside the available timeline")
    windows = np.lib.stride_tricks.sliding_window_view(causal_matrix, lookback, axis=0)
    y = target_raw[origins + horizon]
    return windows.swapaxes(1, 2)[origins - lookback + 1], y, np.isfinite(y)


def fit_transform_seq_scaler(matrix: np.ndarray, train_end: int) -> tuple[np.ndarray, StandardScaler]:
    if not 0 < train_end <= len(matrix):
        raise ValueError("Invalid training boundary")
    scaler = StandardScaler().fit(matrix[:train_end])
    return scaler.transform(matrix).astype(np.float32), scaler
