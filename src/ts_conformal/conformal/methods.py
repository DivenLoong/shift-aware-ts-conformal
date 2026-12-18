"""Online intervals indexed by forecast origin. A label at origin s arrives at s + h."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax

from ts_conformal.eval.metrics import winkler_score


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Left inverse of the weighted empirical CDF, with extended-real endpoints."""
    if q <= 0:
        return -np.inf
    if q >= 1:
        return np.inf
    values, weights = np.asarray(values), np.asarray(weights, dtype=float)
    if (values.shape != weights.shape or values.ndim != 1 or np.isnan(values).any()
            or not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any()):
        raise ValueError("Require aligned observations and nonnegative weights of positive mass")
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, q * cumulative[-1])]])


def _spci(
    released: np.ndarray, horizon: int, p: int, alpha: float, models: list, refit: bool,
) -> tuple[float, float]:
    """Training row j sees errors through j-h. Missing hours stay missing in lag columns."""
    # Each row spans p available lag slots, h-1 unavailable slots, and its label.
    if len(released) >= p + horizon and (refit or not models):
        rows = np.lib.stride_tricks.sliding_window_view(released, p + horizon)
        rows = rows[np.isfinite(rows[:, -1])]
        if len(rows) >= 20:
            from lightgbm import LGBMRegressor

            models.clear()
            for beta in alpha * np.array([0.25, 0.5, 0.75]):
                for q in (beta, 1 - alpha + beta):
                    model = LGBMRegressor(objective="quantile", alpha=float(q), n_estimators=30,
                                          num_leaves=8, min_child_samples=5, n_jobs=1,
                                          verbosity=-1, random_state=42)
                    model.fit(rows[:, :p], rows[:, -1])
                    models.append(model.booster_)
    if not models:
        low, high = np.nanquantile(released, [alpha / 2, 1 - alpha / 2])
        return float(low), float(high)
    x = released[-p:][None, :]
    preds = [float(m.predict(x, num_threads=1)[0]) for m in models]
    pairs = [(min(preds[k], preds[k + 1]), max(preds[k], preds[k + 1])) for k in range(0, len(preds), 2)]
    low, high = min(pairs, key=lambda pair: pair[1] - pair[0])
    return float(low), float(high)


def run_online_conformal(
    method: str, y_true: np.ndarray, y_pred: np.ndarray, is_valid: np.ndarray,
    calib_len: int, horizon: int, alpha: float = 0.1, sigma_hat: np.ndarray | None = None,
    q_low: np.ndarray | None = None, q_high: np.ndarray | None = None, *,
    window_size: int = 720, decay_rho: float = 0.995, gamma: float = 0.01,
    gammas: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05),
    clip_bounds: tuple[float, float] = (0.005, 0.995), eps: float = 1e-8,
    eta: float = 0.01, p: int = 24, refit_every: int = 168,
    use_scale_norm: bool = True, use_decay_window: bool = True, use_expert_agg: bool = True,
) -> dict:
    """Arrays span calibration and test. y_true[s] is the observation at physical time s+h."""
    static = method in {"scp", "normalized_scp", "cqr"}
    factorial = method == "haci_factorial"
    adaptive = factorial or method in {"adaptive_cqr", "aci_raw", "aci_clipped", "agaci"}
    if not (adaptive or static or method in {"weighted_cp", "spci", "quantile_baseline"}):
        raise ValueError(f"Unknown method {method}")
    if not 1 <= horizon < calib_len < len(y_true) or not 0 < alpha < 1:
        raise ValueError("Invalid calibration length, horizon or alpha")
    if min(window_size, p, refit_every) < 1 or not 0 < decay_rho <= 1:
        raise ValueError("Invalid window size, lag count, refit frequency or decay")
    if not 0 < clip_bounds[0] < clip_bounds[1] < 1:
        raise ValueError("Clipping bounds must lie inside (0, 1)")
    scaled = method == "normalized_scp" or (factorial and use_scale_norm)
    decay = method == "weighted_cp" or (factorial and use_decay_window)
    aggregate = method == "agaci" or (factorial and use_expert_agg)
    quantile = method in {"quantile_baseline", "cqr", "adaptive_cqr"}
    if quantile and (q_low is None or q_high is None):
        raise ValueError("Quantile bounds required")
    if scaled and sigma_hat is None:
        raise ValueError("Scale estimates required")
    scale = sigma_hat + eps if scaled else np.ones(len(y_true))
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("Scale must be finite and positive")
    base_lo, base_hi = (q_low, q_high) if quantile else (y_pred, y_pred)
    valid = is_valid & np.isfinite(y_true)
    residuals = np.where(valid, y_true - y_pred, np.nan)
    scores = np.abs(residuals) / scale
    if quantile:
        scores = np.where(valid, np.maximum(q_low - y_true, y_true - q_high), np.nan)

    # Static calibration excludes every target on or beyond the test boundary.
    cutoff = calib_len - horizon
    calib = scores[:cutoff]
    calib = calib[np.isfinite(calib)]
    if not len(calib) and method != "quantile_baseline":
        raise ValueError("No valid calibration scores")
    if static:
        # Split conformal adds one unit of test mass at +infinity.
        radius = weighted_quantile(np.r_[calib, np.inf], np.ones(len(calib) + 1), 1 - alpha)

    n = len(y_true) - calib_len
    rates = np.asarray(gammas if aggregate else (gamma,), dtype=float)
    levels = np.full(len(rates), float(alpha))
    log_weights = np.zeros(len(rates))
    # Scale-normalize online expert updates using strictly calibration-only residuals.
    calib_abs_res = np.abs(residuals[:cutoff])
    calib_abs_res = calib_abs_res[np.isfinite(calib_abs_res)]
    loss_scale = float(max(np.median(calib_abs_res), 1e-6)) if len(calib_abs_res) else 1.0
    lower, upper, trace = np.empty((3, n))
    expert_lo, expert_hi = np.empty((2, n, len(rates)))
    triggers = updates = 0
    models = []
    for i in range(n):
        t = calib_len + i
        s = t - horizon
        # At t=calib_len all earlier labels have already been released. Each
        # subsequent hour releases exactly one new slot, even across data gaps.
        j = s - calib_len
        if adaptive and j >= 0 and valid[s]:
            lo, hi = expert_lo[j], expert_hi[j]
            miss = (y_true[s] < lo) | (y_true[s] > hi)
            levels += rates * (alpha - miss)
            if method != "aci_raw":
                clipped = np.clip(levels, *clip_bounds)
                triggers += np.count_nonzero(clipped != levels)
                updates += len(levels)
                levels = clipped
            # An empty history gives all experts the same infinite interval.
            # There is no relative loss information in that feedback.
            if aggregate and np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(hi >= lo):
                loss = winkler_score(y_true[s], lo, hi, alpha)
                if np.all(np.isfinite(loss)):
                    log_weights -= eta * (loss - loss.min()) / loss_scale

        weights = softmax(log_weights) if aggregate else np.ones(1)
        trace[i] = weights @ levels
        if method == "quantile_baseline":
            lower[i], upper[i] = base_lo[t], base_hi[t]
        elif static:
            lower[i] = base_lo[t] - radius * scale[t]
            upper[i] = base_hi[t] + radius * scale[t]
        elif method == "spci":
            history = residuals[max(0, s + 1 - window_size):s + 1]
            if np.isfinite(history).any():
                lo, hi = _spci(history, horizon, p, alpha, models, i % refit_every == 0)
                lower[i], upper[i] = y_pred[t] + lo, y_pred[t] + hi
            else:
                lower[i], upper[i] = -np.inf, np.inf
        else:
            start = max(0, s + 1 - window_size)
            history = scores[start:s + 1]
            observed = np.flatnonzero(np.isfinite(history))
            values = history[observed]
            mass = decay_rho ** (t - start - observed) if decay else np.ones(len(values))
            if method == "weighted_cp":
                values, mass = np.r_[values, np.inf], np.r_[mass, 1.0]
            for k, level in enumerate(levels):
                if level >= 1:
                    # Explicitly represent empty set as finite inverted bounds (lower > upper)
                    # so coverage is strictly False even when y_true == y_pred, without triggering inf.
                    expert_lo[i, k] = y_pred[t] + 1.0
                    expert_hi[i, k] = y_pred[t] - 1.0
                    continue
                r = weighted_quantile(values, mass, 1 - level) if len(values) else np.inf
                expert_lo[i, k] = base_lo[t] - r * scale[t]
                expert_hi[i, k] = base_hi[t] + r * scale[t]
            if not len(values):
                lower[i], upper[i] = expert_lo[i, 0], expert_hi[i, 0]
            else:
                lower[i], upper[i] = weights @ expert_lo[i], weights @ expert_hi[i]

    infinite = np.isinf(lower) | np.isinf(upper)
    empty = upper < lower
    return dict(lower=lower, upper=upper, alpha_trace=trace,
                clip_trigger_rate=triggers / updates if updates else 0.0,
                inf_count=int(infinite.sum()), empty_count=int(empty.sum()),
                inf_interval_rate=infinite.mean(), empty_interval_rate=empty.mean(),
                norm_scores_calib=np.r_[scores[:cutoff], np.full(horizon, np.nan)],
                norm_scores_test=scores[calib_len:])


def haci_factorial(use_scale_norm: bool, use_decay_window: bool, use_expert_agg: bool,
                   **inputs) -> dict:
    """Factor order is scale normalization, exponential decay, expert aggregation."""
    return run_online_conformal("haci_factorial", use_scale_norm=use_scale_norm,
                                use_decay_window=use_decay_window,
                                use_expert_agg=use_expert_agg, **inputs)
