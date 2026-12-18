"""Forecast diagnostics that retain physical time across missing observations."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp, levene, norm, wasserstein_distance


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray, is_valid: np.ndarray) -> dict:
    valid = is_valid & np.isfinite(y_true) & np.isfinite(y_pred)
    y, pred = y_true[valid], y_pred[valid]
    if not len(y):
        raise ValueError("No valid point forecasts")
    error = y - pred
    denom = np.abs(y) + np.abs(pred)
    smape = np.divide(np.abs(error), denom, out=np.zeros(len(y)), where=denom > 0)
    total = np.sum((y - y.mean()) ** 2)
    return dict(mae=np.abs(error).mean(), rmse=np.sqrt(np.mean(error**2)),
                smape=200 * smape.mean(), r2=1 - np.sum(error**2) / total if total else np.nan,
                n_valid=len(y))


def winkler_score(y_true: np.ndarray | float, lower: np.ndarray | float,
                  upper: np.ndarray | float, alpha: float) -> np.ndarray | float:
    if not 0 < alpha < 1:
        raise ValueError("Expected alpha in (0, 1)")
    lo, hi, yt = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float), np.asarray(y_true, dtype=float)
    penalty = np.maximum(lo - yt, 0.0) + np.maximum(yt - hi, 0.0)
    score = np.where(hi >= lo, (hi - lo) + (2.0 / alpha) * penalty, np.nan)
    return float(score) if score.ndim == 0 else score


def _mean(x: np.ndarray) -> float:
    return float(x.mean()) if x.size else np.nan


def compute_interval_metrics(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, is_valid: np.ndarray,
    alpha: float, rolling_window: int = 720, regime_values: np.ndarray | None = None,
    regime_thresholds: tuple[float, float] | None = None, shift_idx: int | None = None,
) -> dict:
    """Use complete physical windows. Recovery requires a full post-shift window at nominal coverage."""
    valid = is_valid & np.isfinite(y_true) & ~np.isnan(lower) & ~np.isnan(upper)
    if not valid.any() or rolling_window < 1:
        raise ValueError("Need valid intervals and a positive rolling window")
    infinite = np.isinf(lower) | np.isinf(upper)
    empty = upper < lower
    hit = (lower <= y_true) & (y_true <= upper)
    finite = valid & ~infinite & (upper >= lower)
    nominal = 1 - alpha
    coverage = hit[valid].mean()

    def totals(mask: np.ndarray) -> np.ndarray:
        c = np.r_[0, mask.cumsum()]
        return c[rolling_window:] - c[:-rolling_window]

    counts = totals(valid)
    rolling = np.divide(totals(valid & hit), counts, out=np.full(counts.size, np.nan),
                        where=counts > 0)
    deviations = np.abs(rolling[counts > 0] - nominal)
    regimes = {}
    if regime_values is not None or regime_thresholds is not None:
        if regime_values is None or regime_thresholds is None:
            raise ValueError("Regime values require both frozen training thresholds")
        low, high = regime_thresholds
        for name, mask in (("low", regime_values < low),
                           ("mid", (regime_values >= low) & (regime_values < high)),
                           ("extreme_top10", regime_values >= high)):
            regimes[name] = _mean(hit[valid & mask])
    recovery, drop = None, None
    if shift_idx is not None:
        if not 0 <= shift_idx < len(y_true):
            raise ValueError("Shift must be on the evaluation timeline")
        post = rolling[shift_idx:]
        restored = np.flatnonzero(post >= nominal - 0.03)
        if restored.size:
            recovery = int(restored[0] + rolling_window)
        if np.isfinite(post).any():
            drop = max(0.0, nominal - np.nanmin(post))
    return dict(
        coverage=coverage, coverage_error=abs(coverage - nominal),
        mpiw_finite=_mean(upper[finite] - lower[finite]),
        winkler_finite=_mean(winkler_score(y_true[finite], lower[finite], upper[finite], alpha)),
        inf_interval_rate=infinite[valid].mean(), empty_interval_rate=empty[valid].mean(),
        n_valid=int(valid.sum()), rolling_cov_mae=_mean(deviations),
        rolling_cov_max_dev=deviations.max() if deviations.size else np.nan,
        n_non_overlapping_windows=int(np.count_nonzero(counts[::rolling_window])),
        regime_coverage=regimes, recovery_steps=recovery, max_cov_drop=drop,
    )


def diebold_mariano_hac(
    loss_a: np.ndarray, loss_b: np.ndarray, is_valid: np.ndarray, horizon: int,
    bandwidth: int | None = None,
) -> dict:
    valid = is_valid & np.isfinite(loss_a) & np.isfinite(loss_b)
    n = int(valid.sum())
    if n < 2 or horizon < 1:
        raise ValueError("Need two valid losses and a positive horizon")
    if bandwidth is None:
        bandwidth = max(horizon - 1, int(4 * (n / 100.0) ** (2 / 9)))
    if bandwidth < 0:
        raise ValueError("Negative HAC bandwidth")
    diff = loss_a - loss_b
    mean = diff[valid].mean()
    centered = np.where(valid, diff - mean, 0.0)
    # Using unified denominator n over zero-masked physical timeline preserves Bartlett PSD.
    variance = float(np.sum(centered**2) / n)
    for lag in range(1, min(bandwidth + 1, len(diff))):
        cov = float(np.sum(centered[lag:] * centered[:-lag]) / n)
        variance += 2 * (1 - lag / (bandwidth + 1)) * cov
    if variance > 0:
        stat = mean / np.sqrt(variance / n)
    elif variance == 0:
        stat = np.sign(mean) * np.inf if mean else 0.0
    else:
        stat = np.nan
    reference = loss_b[valid].mean()
    return dict(dm_stat=stat, p_value=2 * norm.sf(abs(stat)), mean_diff=mean,
                rel_diff_pct=100 * mean / reference if reference else np.nan,
                bandwidth=bandwidth, n_valid=n)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid p-value")
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(adjusted, 1)[np.argsort(order)].tolist()


def moving_block_bootstrap_ci(
    values: np.ndarray, is_valid: np.ndarray, block_len: int = 24, n_reps: int = 1000,
    alpha: float = 0.05, seed: int = 42,
) -> dict:
    valid = is_valid & np.isfinite(values)
    n = len(values)
    if not 1 <= block_len <= n or not valid.any() or n_reps < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid block bootstrap inputs")
    rng = np.random.default_rng(seed)
    sums = np.r_[0.0, np.where(valid, values, 0).cumsum()]
    counts = np.r_[0, valid.cumsum()]
    lengths = np.minimum(block_len, np.arange(n, 0, -block_len))
    starts = rng.integers(n - block_len + 1, size=(n_reps, len(lengths)))
    ends = starts + lengths
    num = (sums[ends] - sums[starts]).sum(axis=1)
    den = (counts[ends] - counts[starts]).sum(axis=1)
    if not den.any():
        raise ValueError("All bootstrap replicates are empty")
    low, high = np.quantile(num[den > 0] / den[den > 0], [alpha / 2, 1 - alpha / 2])
    return dict(mean=values[valid].mean(), ci_low=low, ci_high=high)


def nonconformity_stability_metrics(
    scores_calib: np.ndarray, scores_test_by_season: dict[str, np.ndarray],
) -> dict:
    """Apply separately to raw and scale-normalized scores, retaining the same season masks."""
    calib = scores_calib[np.isfinite(scores_calib)]
    result = {}
    for season, scores in scores_test_by_season.items():
        test = scores[np.isfinite(scores)]
        result[season] = dict(ks=ks_2samp(calib, test).statistic,
                              wasserstein=wasserstein_distance(calib, test),
                              levene_p=levene(calib, test).pvalue)
    return result
