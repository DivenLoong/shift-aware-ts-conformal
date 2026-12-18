"""Direct h-step forecasts on an AR(2) process with a known daily driver."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge

from ts_conformal.data.splits import FourWaySplit


def generate_synthetic_scenario(
    scenario: str, horizon: int = 1, n_total: int = 6000, seed: int = 42,
) -> dict:
    if not 1 <= horizon < 1200 or n_total <= 2000 + horizon:
        raise ValueError("Need nonempty supervised training and test periods")
    n_origins = n_total - horizon
    splits = FourWaySplit(0, 1200, 1200, 1600, 1600, 2000, 2000, n_origins)
    # Simulate exactly n_total physical observations so every supervised origin satisfies t + horizon < n_total.
    time = np.arange(n_total)
    step = time - horizon - splits.test_start
    phase = 2 * np.pi * time / 24
    driver = np.sin(phase)
    level = np.zeros_like(driver)
    sigma = np.ones_like(driver)
    if scenario == "S1_abrupt_shift":
        level[step >= 1500] = 2.5
        sigma[step >= 1500] = 3.0
    elif scenario == "S2_gradual_drift":
        level = 3 * np.clip(step / (n_total - splits.test_start), 0, 1)
        sigma += level / 2
    elif scenario == "S3_heteroscedastic":
        # Covariate-driven conditional heteroscedasticity present throughout (learnable from Train)
        # with mild amplitude amplification in Test.
        sigma = (0.4 + 2.6 * driver**2) * (1.0 + 0.4 * (step >= 0))
    elif scenario == "S4_periodic_regime":
        high = (step >= 0) & ((step // 500) % 2 == 0)
        level[high], sigma[high] = -1.5, 2.5
    else:
        raise ValueError(f"Unknown scenario {scenario}")

    shock = np.random.default_rng(seed).normal(size=len(time)) * sigma
    y = np.zeros(len(time) + 2)
    for i, innovation in enumerate(shock + level + 0.7 * driver):
        y[i + 2] = 1.25 * y[i + 1] - 0.35 * y[i] + innovation
    X = np.column_stack((y[2:2+n_origins], y[1:1+n_origins], driver[:n_origins], np.cos(phase[:n_origins])))
    truth = y[2 + horizon:2 + n_total]
    # Produce causal warm-up residuals within Train, then freeze one final fit.
    pred = X[:, 0].copy()
    for t in range(horizon, splits.train_end, 24):
        stop = t - horizon + 1
        block = slice(t, min(t + 24, splits.train_end))
        pred[block] = Ridge().fit(X[:stop], truth[:stop]).predict(X[block])
    stop = splits.train_end - horizon
    model = Ridge().fit(X[:stop], truth[:stop])
    pred[splits.train_end:] = model.predict(X[splits.train_end:])

    # The h-step innovation is a sum of h shared shocks with AR impulse weights.
    impulse = np.zeros(horizon + 1)
    impulse[1] = 1
    for k in range(2, horizon + 1):
        impulse[k] = 1.25 * impulse[k - 1] - 0.35 * impulse[k - 2]
    true_sigma = np.sqrt(np.convolve(sigma[1:]**2, impulse[1:]**2, mode="valid"))[:n_origins]
    # Causal local scale combines (a) covariate-driven conditional volatility fit strictly on Train
    # and (b) delayed rolling residual std (strictly using released errors <= t - horizon).
    train_abs_res = np.abs(truth[:stop] - pred[:stop])
    X_vol = np.column_stack((np.ones(n_origins), driver[:n_origins] ** 2, np.cos(phase[:n_origins]) ** 2))
    vol_model = Ridge(alpha=1.0).fit(X_vol[:stop], train_abs_res)
    cond_scale = np.clip(vol_model.predict(X_vol), 0.1, None) * np.sqrt(np.pi / 2.0)
    released = pd.Series(truth - pred).shift(horizon)
    roll_scale = released.rolling(48, min_periods=2).std().fillna(float(np.std(truth[:stop] - pred[:stop]))).clip(lower=0.1).to_numpy()
    # Combine covariate volatility ratio with delayed rolling level so both S3 (fast covariate
    # heteroscedasticity) and S1/S2/S4 (level/scale shifts) are tracked strictly causally.
    base_cond = max(float(np.mean(cond_scale[:stop])), 0.1)
    scale = np.clip(roll_scale * (cond_scale / base_cond), 0.05, None)
    radius = norm.ppf(0.95) * scale
    test_len = n_origins - splits.test_start
    shifts = {"S1_abrupt_shift": [1500], "S2_gradual_drift": [0],
              "S3_heteroscedastic": [0], "S4_periodic_regime": range(0, test_len, 500)}
    return dict(y_true=truth, y_pred=pred, sigma_hat=scale, q_low=pred - radius,
                q_high=pred + radius, is_valid=np.ones(n_origins, dtype=bool), splits=splits,
                shift_indices=[i for i in shifts[scenario] if i < test_len],
                true_sigma=true_sigma)
