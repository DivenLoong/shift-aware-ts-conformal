"""Small deterministic guards for origin-time alignment and evaluation."""

from itertools import combinations, product
from math import erfc, sqrt

import numpy as np
import pandas as pd
import pytest
import torch

from ts_conformal.conformal.methods import haci_factorial, run_online_conformal, weighted_quantile
from ts_conformal.data.preprocessing import (
    CausalFeatureBuilder, build_sequence_windows, fit_transform_seq_scaler,
)
from ts_conformal.data.splits import (
    make_beijing_splits, make_etth1_splits, make_expanding_oof_folds, supervised_origin_indices,
)
from ts_conformal.data.synthetic import generate_synthetic_scenario
from ts_conformal.eval.metrics import (
    compute_interval_metrics, diebold_mariano_hac, holm_bonferroni, moving_block_bootstrap_ci,
    winkler_score,
)
from ts_conformal.models.baselines import QuantileLightGBMForecaster, SeasonalNaive24
from ts_conformal.models.dlinear import DLinear, SeriesDecomp
from ts_conformal.models.drh import SimpleBlendForecaster, generate_strict_causal_oof
from ts_conformal.models.patchtst import PatchTST


def frame(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=["y", "TEMP", "DEWP", "WSPM"],
                      index=pd.date_range("2020-01-01", periods=n, freq="h"))
    df["wd"] = np.resize(["N", "E", "SW", "NW"], n)
    df.iloc[:2] = np.nan
    df.iloc[55:61] = np.nan
    return df.assign(target_raw=df.y)


def test_causal_features_and_windows() -> None:
    df = frame()
    neighbor = df[["y"]] * 2
    builder = CausalFeatureBuilder("y", ["TEMP", "DEWP", "WSPM"], "wd",
                                   lags=(0, 1, 6), rolling_windows=(6,))
    builder.fit(df.iloc[:100], {"east": neighbor.iloc[:100]})
    x = builder.transform(df, {"east": neighbor})
    future, other = df.copy(), neighbor.copy()
    future.iloc[121:, :4] = 1e6
    future.loc[future.index[121:], "wd"] = "S"
    other.iloc[121:] = -1e6
    changed = builder.transform(future, {"east": other})
    pd.testing.assert_frame_equal(x.iloc[:121], changed.iloc[:121], check_exact=True)
    assert x.to_numpy().dtype == np.float32 and np.isfinite(x).all().all()
    assert x.y.iloc[0] == np.float32(df.y.iloc[:100].median())
    assert x.staleness_y.iloc[54:62].tolist() == [0, 1, 2, 3, 4, 5, 6, 0]
    assert x.y_lag6.iloc[30] == x.y.iloc[24]
    assert x.spatial_mean_diff.iloc[30] == -x.y.iloc[30]
    with pytest.raises(ValueError):
        CausalFeatureBuilder("y", [], lags=(-1,))
    z, scaler = fit_transform_seq_scaler(x.to_numpy(), 100)
    np.testing.assert_allclose(scaler.mean_, x.iloc[:100].to_numpy().mean(0, dtype=float))
    windows, labels, valid = build_sequence_windows(z, df.y.to_numpy(), np.array([50, 60]), 8, 6)
    np.testing.assert_array_equal(windows[0], z[43:51])
    assert valid.tolist() == [False, True] and labels[1] == df.y.iloc[66]


@pytest.mark.parametrize("horizon", [1, 6, 24, 96])
def test_disjoint_supervision(horizon: int) -> None:
    groups = []
    for start in range(0, 1200, 300):
        origins = supervised_origin_indices(start, start + 300, horizon, 95)
        assert origins[0] == max(95, start)
        assert origins[-1] + horizon == start + 299
        groups.append(set(origins + horizon))
    assert all(a.isdisjoint(b) for a, b in combinations(groups, 2))
    for fold in make_expanding_oof_folds(2400, horizon, 95):
        a, b, c, d = (fold[k] for k in ("inner_train_end", "inner_val_end", "oof_start", "oof_end"))
        assert a < b == c < d <= 2400
        for left, right in ((0, a), (a, b), (c, d)):
            assert (supervised_origin_indices(left, right, horizon, 95) + horizon < right).all()


def test_config_slices() -> None:
    index = frame().index
    cfg = {"splits": {f"{name}_{side}": str(index[i * 60 + offset])
                      for i, name in enumerate(("train", "val", "calib", "test"))
                      for side, offset in (("start", 0), ("end", 59))}}
    split = make_beijing_splits(index, cfg)
    assert split.train_end == split.val_start == 60 and split.test_end == 240
    e1 = dict(train_slice=[0, 10], val_slice=[10, 20], test_slice=[20, 30])
    split = make_etth1_splits({"protocol_e1_official": e1}, "E1")
    assert split.calib_start == split.calib_end == split.val_end == split.test_start


def test_oof_fold_isolation() -> None:
    df = frame()
    fold = make_expanding_oof_folds(len(df), 6, 11)[0]
    start, end = fold["oof_start"], fold["oof_end"]
    changed = df.copy()
    changed.iloc[end:, [0, 1, 5]] = 1e5

    def oof(data: pd.DataFrame) -> np.ndarray:
        return generate_strict_causal_oof(
            data, len(df), 6, 12, dict(target_col="y", numeric_cols=["TEMP"]),
            epochs=2, batch_size=64, device="cpu", seed=7,
        )

    before, after = oof(df), oof(changed)
    assert np.isfinite(before[start:end-6]).all()
    assert np.isnan(before[:start]).all() and np.isnan(before[end-6:end]).all()
    np.testing.assert_array_equal(before[start:end], after[start:end])
    assert not np.array_equal(before[end:], after[end:], equal_nan=True)


@pytest.mark.parametrize("horizon,lag", [(1, 23), (6, 18), (24, 0), (96, 0)])
def test_seasonal_naive(horizon: int, lag: int) -> None:
    y = np.arange(101.0)
    origins = np.array([42, 100])
    np.testing.assert_array_equal(SeasonalNaive24().predict(y, origins, horizon), origins - lag)


def online_data(n_calib: int = 38) -> dict:
    rng = np.random.default_rng(8)
    n = n_calib + 64
    y, pred = rng.normal(size=(2, n))
    valid = np.ones(n, dtype=bool)
    valid[4::9] = False
    return dict(y_true=y, y_pred=pred, is_valid=valid, calib_len=n_calib, horizon=6,
                alpha=0.1, q_low=pred - 1, q_high=pred + 1, sigma_hat=1 + np.abs(pred))


@pytest.mark.parametrize("method", ["aci_raw", "aci_clipped", "agaci", "spci",
                                     "haci_factorial", "adaptive_cqr", "weighted_cp"])
def test_delayed_feedback(method: str) -> None:
    data = online_data()
    i = 15
    t = data["calib_len"] + i
    # Keep SPCI in its empirical warm-up here. A separate test exercises the refits.
    first = run_online_conformal(method, **data, window_size=40)
    data["y_true"][t - data["horizon"] + 1:] += 1e5
    second = run_online_conformal(method, **data, window_size=40)
    for key in ("lower", "upper", "alpha_trace"):
        np.testing.assert_array_equal(first[key][:i+1], second[key][:i+1])


def test_spci_refit_delay() -> None:
    data = online_data(100)
    first = run_online_conformal("spci", **data, refit_every=12)
    data["y_true"][100 + 24 - 6 + 1:] -= 1e6
    second = run_online_conformal("spci", **data, refit_every=12)
    for key in ("lower", "upper"):
        np.testing.assert_array_equal(first[key][:25], second[key][:25])
    assert np.any(first["upper"][25:] != second["upper"][25:])


def test_release_hour_gaps_and_static_cutoff() -> None:
    data = online_data()
    data["is_valid"][:] = True
    data["y_true"] = data["y_pred"] + 1
    c, h = data["calib_len"], data["horizon"]
    data["y_true"][c-h:c] += 100
    scp = run_online_conformal("scp", **data)
    np.testing.assert_allclose(scp["upper"], data["y_pred"][c:] + 1)
    data["y_true"][c:c+2] += 1e4
    data["is_valid"][c] = False
    trace = run_online_conformal("aci_raw", **data, gamma=0.1)["alpha_trace"]
    np.testing.assert_allclose(trace[:h+1], 0.1)
    assert trace[h+1] == pytest.approx(0.01)


@pytest.mark.parametrize("switches", list(product([False, True], repeat=3)))
def test_factorial(switches: tuple[bool, bool, bool]) -> None:
    data = online_data()
    out = haci_factorial(*switches, **data)
    assert np.all(out["lower"] <= out["upper"])
    assert out["alpha_trace"].shape == (64,)
    if not any(switches):
        ref = run_online_conformal("aci_clipped", **data)
        np.testing.assert_array_equal(out["upper"], ref["upper"])


def test_unclipped_extremes_and_clipping() -> None:
    data = online_data()
    c = data["calib_len"]
    data["is_valid"][:] = True
    data["y_pred"][:] = 0
    data["y_true"][:c] = 1
    data["y_true"][c:] = np.arange(10, 74)
    result = run_online_conformal("aci_raw", **data, gamma=0.5)
    inf = result["alpha_trace"] <= 0
    assert result["inf_count"] == inf.sum() > 0
    assert np.isneginf(result["lower"][inf]).all() and np.isposinf(result["upper"][inf]).all()
    clipped = run_online_conformal("aci_clipped", **data, gamma=0.5)
    assert clipped["clip_trigger_rate"] > 0 and clipped["inf_count"] == 0
    data["y_true"][c:] = 0.0
    result = run_online_conformal("aci_raw", **data, gamma=0.5)
    empty = result["alpha_trace"] >= 1
    assert result["empty_count"] == empty.sum() > 0
    assert np.all(result["lower"][empty] > result["upper"][empty])
    # Empty interval must NEVER be counted as covered even when y_true == y_pred == 0.
    empty_metrics = compute_interval_metrics(
        data["y_true"][c:][empty], result["lower"][empty], result["upper"][empty],
        np.ones(empty.sum(), dtype=bool), 0.1, rolling_window=1,
    )
    assert empty_metrics["coverage"] == 0.0
    assert empty_metrics["empty_interval_rate"] == 1.0
    assert empty_metrics["inf_interval_rate"] == 0.0


def test_analytic_metrics() -> None:
    x, w = np.array([7, 1, 4]), np.array([1, 2, 1])
    assert [weighted_quantile(x, w, q) for q in (0, 0.5, 0.51, 0.75, 0.8, 1)] == [
        -np.inf, 1, 4, 4, 7, np.inf]
    np.testing.assert_array_equal(winkler_score(np.array([-1, 1, 4]), 0, 2, 0.2), [12, 2, 22])
    assert np.isnan(winkler_score(1.0, 8.0, -8.0, 0.1))
    assert holm_bonferroni([0.04, 0.01, 0.03, 0.9]) == pytest.approx([0.09, 0.04, 0.09, 0.9])
    b = np.full(5, 2.0)
    a = b + [1, 2, 999, 4, 5]
    valid = np.array([True, True, False, True, True])
    result = diebold_mariano_hac(a, b, valid, horizon=3, bandwidth=2)
    # Centered valid losses [-2, -1, gap(0), 1, 2], n=4.
    # Unified-denominator Bartlett PSD: gamma_0=2.5, gamma_1=(2+2)/4=1.0, gamma_2=(-1)/4=-0.25.
    # var = 2.5 + 2*(2/3)*1.0 + 2*(1/3)*(-0.25) = 11/3.
    stat = 3 / sqrt((11 / 3) / 4)
    assert result == pytest.approx(dict(dm_stat=stat, p_value=erfc(stat / sqrt(2)),
                                        mean_diff=3, rel_diff_pct=150, bandwidth=2, n_valid=4))
    assert diebold_mariano_hac(a, b, valid, 6)["bandwidth"] == 5


def test_physical_rolling_windows_and_bootstrap() -> None:
    valid = np.array([True, False, True, True, True, True])
    y = np.array([0, 9, 2, 0, 0, 0])
    result = compute_interval_metrics(y, -np.ones(6), np.ones(6), valid, 0.1,
                                      rolling_window=2, shift_idx=2,
                                      regime_values=y, regime_thresholds=(1, 2))
    assert result["rolling_cov_mae"] == pytest.approx(np.mean([0.1, 0.9, 0.4, 0.1, 0.1]))
    assert result["n_non_overlapping_windows"] == 3
    assert result["regime_coverage"]["extreme_top10"] == 0
    assert result["recovery_steps"] == 3
    assert moving_block_bootstrap_ci(y, valid, block_len=6) == pytest.approx(
        dict(mean=0.4, ci_low=0.4, ci_high=0.4))


def test_synthetic_horizon_alignment() -> None:
    one = generate_synthetic_scenario("S1_abrupt_shift", 1, n_total=6000)
    six = generate_synthetic_scenario("S1_abrupt_shift", 6, n_total=6000)
    assert len(one["y_true"]) == 6000 - 1 and one["splits"].test_end == 6000 - 1
    assert len(six["y_true"]) == 6000 - 6 and six["splits"].test_end == 6000 - 6
    np.testing.assert_array_equal(one["y_true"][5:3005], six["y_true"][:3000])
    assert six["shift_indices"] == [1500]
    assert six["true_sigma"][3500] > six["true_sigma"][3499]
    err = (six["y_true"] - six["y_pred"])[1200:3400]
    assert np.corrcoef(err[1:], err[:-1])[0, 1] > 0.5


def test_model_shapes_and_blend() -> None:
    x = torch.randn(3, 24, 2)
    seasonal, trend = SeriesDecomp()(x)
    torch.testing.assert_close(seasonal + trend, x)
    for model in (DLinear, PatchTST):
        assert model(24, 6, 2, True)(x).shape == (3, 6, 2)
        assert model(24, 6, 2)(x).shape == (3, 1)
    blend = SimpleBlendForecaster().fit(np.array([0.1, 2.0]), np.zeros(2), np.array([1, 4]))
    assert blend.w == 0.5


def test_quantile_lightgbm() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(150, 3))
    y = X[:, 0] + rng.normal(size=len(X))
    m10 = QuantileLightGBMForecaster(alpha=0.10, n_estimators=10, subsample=0.8, n_jobs=1)
    m20 = QuantileLightGBMForecaster(alpha=0.20, n_estimators=10, subsample=0.8, n_jobs=1)
    m10.fit(X[:100], y[:100], X[100:125], y[100:125])
    m20.fit(X[:100], y[:100], X[100:125], y[100:125])
    out10, out20 = m10.predict(X[125:]), m20.predict(X[125:])
    assert (out10["q_low"] <= out10["q_med"]).all() and (out10["q_med"] <= out10["q_high"]).all()
    assert (out10["sigma_hat"] > 0).all()
    # Scale sigma_hat must remain bit-identical across alpha sensitivity runs.
    np.testing.assert_array_equal(out10["sigma_hat"], out20["sigma_hat"])
    assert m10.models[0.50].model.get_params()["subsample_freq"] == 1


@pytest.mark.parametrize("method", ["agaci", "haci_factorial"])
def test_experts_recover_after_empty_history(method: str) -> None:
    data = online_data()
    c = data["calib_len"]
    data["is_valid"][c:c+30] = False
    data["is_valid"][c+30:] = True
    result = run_online_conformal(method, **data, window_size=12)
    assert result["inf_count"] > 0
    assert not np.isnan(result["lower"]).any()
    assert np.isfinite(result["upper"][-10:]).all()
    assert np.isfinite(result["alpha_trace"]).all()


@pytest.mark.parametrize("method", ["quantile_baseline", "scp", "normalized_scp", "cqr"])
def test_static_calibration_mass_and_signed_scores(method: str) -> None:
    pred = np.zeros(20)
    # Nine calibration scores. With unit test mass, the 90% quantile is the maximum.
    y = np.r_[np.arange(1, 10), np.full(11, 200)]
    scale = np.r_[np.ones(10), np.full(10, 2)]
    result = run_online_conformal(method, y, pred, np.ones(20, bool), calib_len=10,
                                  horizon=1, sigma_hat=scale, eps=0,
                                  q_low=pred - 12, q_high=pred + 12)
    radius = {"quantile_baseline": 12, "scp": 9, "normalized_scp": 18, "cqr": 9}[method]
    np.testing.assert_array_equal(result["lower"], -radius)
    np.testing.assert_array_equal(result["upper"], radius)
    assert np.isnan(result["norm_scores_calib"][-1])


def test_synthetic_forecasts_do_not_anticipate_regime() -> None:
    stable = generate_synthetic_scenario("S1_abrupt_shift", horizon=6)
    changed = generate_synthetic_scenario("S4_periodic_regime", horizon=6)
    assert stable["y_true"][2000] != changed["y_true"][2000]
    for key in ("sigma_hat", "q_low", "q_high", "y_pred"):
        np.testing.assert_array_equal(stable[key][:2006], changed[key][:2006])
    assert stable["sigma_hat"][2006] != changed["sigma_hat"][2006]
