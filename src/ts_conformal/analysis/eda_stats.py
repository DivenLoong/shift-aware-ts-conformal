"""Descriptive diagnostics only. Imputation for decomposition never feeds forecasting."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, levene, wasserstein_distance

from ts_conformal.data.preprocessing import load_beijing_station_df, load_etth1_df
from ts_conformal.data.splits import FourWaySplit, make_beijing_splits, make_etth1_splits


def _missingness(series: pd.Series) -> dict:
    missing = series.isna()
    hour = series.index.hour
    season = series.index.month % 12 // 3
    result = dict(rate=missing.mean(), max_gap=int(missing.groupby((~missing).cumsum()).sum().max()))
    for name, group in (("hour", hour), ("season", season)):
        result[f"rate_by_{name}"] = missing.groupby(group).mean().to_dict()
        result[f"corr_{name}"] = missing.astype(float).corr(pd.Series(group, index=series.index)) \
            if missing.nunique() > 1 else None
    return result


def _time_series(target: pd.Series, train_end: int) -> dict:
    from statsmodels.tsa.seasonal import STL
    from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

    tests = {}
    for name, series in (("train", target.iloc[:train_end]), ("full", target)):
        x = series.ffill().dropna().to_numpy()
        tests[name] = {}
        for test, func in (("adf", adfuller), ("kpss", kpss)):
            stat, p_value, lag = func(x)[:3]
            tests[name][test] = dict(statistic=stat, p_value=p_value, lags=lag)
    x = target.ffill().dropna().to_numpy()
    stl = STL(x, period=24).fit()
    variances = np.array([np.var(stl.trend), np.var(stl.seasonal), np.var(stl.resid)])
    power = np.abs(np.fft.rfft(x - x.mean())) ** 2
    top = np.argsort(power[1:])[-5:][::-1] + 1
    return dict(stationarity=tests,
                stl_variance_pct=dict(zip(("trend", "seasonal", "resid"),
                                          100 * variances / variances.sum())),
                fft_periods=len(x) / top, acf=acf(x, nlags=72, fft=True)[1:],
                pacf=pacf(x, nlags=72, method="ywm")[1:])


def _shift(reference: pd.Series, current: pd.Series) -> dict:
    ref, cur = reference.dropna(), current.dropna()
    if not len(cur) or not len(ref):
        return dict(wasserstein=np.nan, ks=np.nan, ks_p=np.nan)
    ks = ks_2samp(ref, cur)
    return dict(wasserstein=wasserstein_distance(ref, cur), ks=ks.statistic, ks_p=ks.pvalue)


def _heteroscedasticity(y: pd.Series) -> dict:
    from statsmodels.stats.diagnostic import het_arch

    groups = [s.dropna().to_numpy() for _, s in y.groupby(y.index.month % 12 // 3)
              if s.notna().sum() >= 2]
    # A single calendar month cannot support a between-season test.
    seasonal = levene(*groups) if len(groups) >= 2 else None
    changes = y.diff().dropna()
    arch = het_arch(changes, nlags=24) if len(changes) > 50 else None
    return dict(levene_stat=seasonal.statistic if seasonal else None,
                levene_p=seasonal.pvalue if seasonal else None,
                arch_lm=arch[0] if arch else None, arch_p=arch[1] if arch else None)


def _eda(df: pd.DataFrame, split: FourWaySplit, covariates: list[str], cols: list[str]) -> dict:
    train = df.iloc[split.train_start:split.train_end]
    test = df.iloc[split.test_start:split.test_end]
    stages = {name: df.iloc[getattr(split, name + "_start"):getattr(split, name + "_end")]
              for name in ("train", "val", "calib", "test")}
    stages.update({str(month): rows for month, rows in test.groupby(test.index.to_period("M"))})
    inputs, targets, variance = {}, {}, {}
    for name, rows in stages.items():
        inputs[name] = {col: _shift(train[col], rows[col]) for col in covariates}
        y = rows.target_raw
        targets[name] = dict(**_shift(train.target_raw, y), mean=y.mean(), std=y.std(),
                             q90=y.quantile(0.9))
        variance[name] = _heteroscedasticity(y)
    variance["full"] = _heteroscedasticity(df.target_raw)
    return dict(missingness={col: _missingness(df[col]) for col in cols},
                **_time_series(df.target_raw, split.train_end),
                input_shift=inputs, target_shift=targets, heteroscedasticity=variance)


def run_beijing_eda(raw_dir: Path, cfg: dict) -> dict:
    primary = cfg["primary_station"]
    df = load_beijing_station_df(raw_dir, primary)
    spec = cfg["features"]
    result = _eda(df, make_beijing_splits(df.index, cfg), ["TEMP", "WSPM", "PRES", "NO2", "PM10"],
                  [cfg["target_col"], *spec["exogenous_numeric"], spec["wind_dir_col"]])
    stations = sorted((raw_dir / "beijing_air" / "csv").glob("PRSA_Data_*.csv"))
    if len(stations) != 12:
        raise ValueError("Expected the complete set of 12 Beijing stations")
    targets = {primary: df.target_raw}
    for path in stations:
        name = path.stem.split("_")[2]
        if name != primary:
            targets[name] = load_beijing_station_df(raw_dir, name).target_raw
    spatial = pd.DataFrame(targets)
    result["spatial_spearman"] = spatial.corr(method="spearman").to_dict()
    # Positive lag k compares primary(t) with station(t-k).
    result["cross_correlation"] = {
        name: {k: df.target_raw.corr(y.shift(k)) for k in range(-6, 7)}
        for name, y in targets.items()
    }
    return result


def run_etth1_eda(raw_dir: Path, cfg: dict) -> dict:
    df = load_etth1_df(raw_dir, cfg["total_used_hours"])
    cols = cfg["all_channels"]
    return _eda(df, make_etth1_splits(cfg, "E2"), [c for c in cols if c != cfg["target_col"]], cols)
