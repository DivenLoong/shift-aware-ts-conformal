"""Stage 4 & 5: ETTh1 Dual-Protocol (E1 Official Multivariate + E2 Conformal) &
Beijing Cross-Site Replication vs Zero-Shot/Few-Shot Conformal Transfer."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
import torch

from ts_conformal.conformal.methods import haci_factorial, run_online_conformal
from ts_conformal.data.preprocessing import (
    CausalFeatureBuilder,
    build_sequence_windows,
    fit_transform_seq_scaler,
    load_beijing_station_df,
    load_etth1_df,
)
from ts_conformal.data.splits import make_beijing_splits, make_etth1_splits, supervised_origin_indices
from ts_conformal.eval.metrics import (
    compute_interval_metrics,
    compute_point_metrics,
    diebold_mariano_hac,
    holm_bonferroni,
    winkler_score,
)
from ts_conformal.models.baselines import (
    LightGBMForecaster,
    PersistenceNaive,
    QuantileLightGBMForecaster,
    RidgeForecaster,
    SeasonalNaive24,
)
from ts_conformal.models.dlinear import fit_dlinear, predict_dlinear
from ts_conformal.models.drh import DRHForecaster, SimpleBlendForecaster, StackingForecaster, generate_strict_causal_oof
from ts_conformal.models.patchtst import fit_patchtst, predict_patchtst
from ts_conformal.utils import dict_sha256, env_fingerprint, load_yaml, project_root, save_json, seed_everything


def _build_multi_step_targets(mat: np.ndarray, origins: np.ndarray, lookback: int, horizon: int):
    X_list = np.lib.stride_tricks.sliding_window_view(mat, lookback, axis=0).swapaxes(1, 2)[origins - lookback + 1]
    Y_list = np.lib.stride_tricks.sliding_window_view(mat, horizon, axis=0).swapaxes(1, 2)[origins + 1]
    return X_list.astype(np.float32), Y_list.astype(np.float32)


def run_etth1_e1(raw_dir, cfg, out_dir, device):
    print("\n=== [07] ETTh1 Protocol E1: Official Multivariate (7-channel) Reproduction ===", flush=True)
    df = load_etth1_df(raw_dir, cfg["total_used_hours"])
    split = make_etth1_splits(cfg, "E1")
    spec = cfg["protocol_e1_official"]
    mat_raw = df[cfg["all_channels"]].to_numpy(dtype=np.float32)
    mat_norm, _ = fit_transform_seq_scaler(mat_raw, split.train_end)
    lookback = spec["lookback_window"]

    rows = []
    for h in spec["horizons"]:
        tr_idx = supervised_origin_indices(split.train_start, split.train_end, h, lookback - 1)
        va_idx = supervised_origin_indices(split.val_start, split.val_end, h, lookback - 1)
        te_idx = supervised_origin_indices(split.test_start, split.test_end, h, lookback - 1)
        X_tr, Y_tr = _build_multi_step_targets(mat_norm, tr_idx, lookback, h)
        X_va, Y_va = _build_multi_step_targets(mat_norm, va_idx, lookback, h)
        X_te, Y_te = _build_multi_step_targets(mat_norm, te_idx, lookback, h)
        t_kw = dict(epochs=spec["deep_epochs"], batch_size=spec["deep_batch_size"],
                    lr=spec["deep_lr"], patience=spec["deep_patience"])

        for seed in spec["seeds"]:
            seed_everything(seed)
            m_dl = fit_dlinear(X_tr, Y_tr, X_va, Y_va, horizon=h, multivariate_all_channels=True, seed=seed, device=device, **t_kw)
            p_dl = predict_dlinear(m_dl, X_te)
            mse_dl = float(np.mean((p_dl - Y_te) ** 2))
            mae_dl = float(np.mean(np.abs(p_dl - Y_te)))
            rows.append({"protocol": "E1_official_multivariate", "horizon": h, "model": "DLinear", "seed": seed, "std_mse": mse_dl, "std_mae": mae_dl})

            m_pt = fit_patchtst(X_tr, Y_tr, X_va, Y_va, horizon=h, multivariate_all_channels=True, seed=seed, device=device, **t_kw)
            p_pt = predict_patchtst(m_pt, X_te)
            mse_pt = float(np.mean((p_pt - Y_te) ** 2))
            mae_pt = float(np.mean(np.abs(p_pt - Y_te)))
            rows.append({"protocol": "E1_official_multivariate", "horizon": h, "model": "PatchTST", "seed": seed, "std_mse": mse_pt, "std_mae": mae_pt})
            print(f"  [ETTh1-E1 H={h} s={seed}] DLinear MSE={mse_dl:.4f} MAE={mae_dl:.4f} | PatchTST MSE={mse_pt:.4f} MAE={mae_pt:.4f}", flush=True)

    df_e1 = pd.DataFrame(rows)
    df_e1.to_csv(out_dir / "etth1_e1_official_per_seed.csv", index=False)
    df_e1.groupby(["horizon", "model"], as_index=False).agg(
        std_mse_mean=("std_mse", "mean"), std_mse_std=("std_mse", "std"),
        std_mae_mean=("std_mae", "mean"), std_mae_std=("std_mae", "std"),
    ).to_csv(out_dir / "etth1_e1_official_summary.csv", index=False)


def run_etth1_e2(raw_dir, cfg, out_dir, device):
    print("\n=== [07] ETTh1 Protocol E2: Unified OT Forecasting & Conformal Calibration ===", flush=True)
    df = load_etth1_df(raw_dir, cfg["total_used_hours"])
    split = make_etth1_splits(cfg, "E2")
    spec = cfg["protocol_e2_conformal"]
    ccfg = cfg["conformal"]
    exo = [c for c in cfg["all_channels"] if c != cfg["target_col"]]
    lookback = spec["lookback_window"]
    min_hist = max(lookback - 1, max(spec["lags"]))
    y_raw = df["target_raw"].to_numpy()

    builder = CausalFeatureBuilder(
        target_col=cfg["target_col"], numeric_cols=exo, wind_dir_col=None,
        lags=spec["lags"], rolling_windows=spec["rolling_windows"], spatial_lags=(),
        info_level="multi_local",
    ).fit(df.iloc[: split.train_end])
    X_tab = builder.transform(df).to_numpy(dtype=np.float32)

    seq_b = CausalFeatureBuilder(
        target_col=cfg["target_col"], numeric_cols=exo, wind_dir_col=None,
        lags=(0,), rolling_windows=(), spatial_lags=(), info_level="multi_local",
    ).fit(df.iloc[: split.train_end])
    sdf = seq_b.transform(df)
    seq_mat, seq_sc = fit_transform_seq_scaler(sdf.to_numpy(), split.train_end)
    t_idx = sdf.columns.get_loc(cfg["target_col"])
    center, sc_std = float(seq_sc.mean_[t_idx]), float(seq_sc.scale_[t_idx])
    y_norm = (y_raw - center) / sc_std
    y_causal = df["OT"].ffill().to_numpy()

    train_y = y_raw[split.train_start : split.train_end]
    reg_thr = (float(np.quantile(train_y, 0.50)), float(np.quantile(train_y, 0.90)))

    pt_rows, cf_rows, fac_rows, dm_rows = [], [], [], []
    lgb_params = dict(n_estimators=500, learning_rate=0.04, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=25, n_jobs=-1)

    for h in spec["horizons"]:
        tr_idx = supervised_origin_indices(split.train_start, split.train_end, h, min_hist)
        va_idx = supervised_origin_indices(split.val_start, split.val_end, h, min_hist)
        te_idx = supervised_origin_indices(split.test_start, split.test_end, h, min_hist)
        ct_idx = np.arange(split.calib_start, split.test_end - h, dtype=np.int64)
        calib_len = split.test_start - split.calib_start
        y_tr, y_va, y_te, y_ct = y_raw[tr_idx + h], y_raw[va_idx + h], y_raw[te_idx + h], y_raw[ct_idx + h]
        va_valid, te_valid, ct_valid = np.isfinite(y_va), np.isfinite(y_te), np.isfinite(y_ct)

        X_tr_s, y_tr_s, _ = build_sequence_windows(seq_mat, y_norm, tr_idx, lookback, h)
        X_va_s, y_va_s, _ = build_sequence_windows(seq_mat, y_norm, va_idx, lookback, h)
        X_ct_s, _, _ = build_sequence_windows(seq_mat, y_norm, ct_idx, lookback, h)
        X_te_s, _, _ = build_sequence_windows(seq_mat, y_norm, te_idx, lookback, h)

        # Deterministic baselines
        for bname, bobj in (("PersistenceNaive", PersistenceNaive()), ("SeasonalNaive24", SeasonalNaive24())):
            p_va, p_te = bobj.predict(y_causal, va_idx, h), bobj.predict(y_causal, te_idx, h)
            pt_rows.append({"horizon": h, "model": bname, "seed": 0,
                            "val_mae": compute_point_metrics(y_va, p_va, va_valid)["mae"],
                            **{f"test_{k}": v for k, v in compute_point_metrics(y_te, p_te, te_valid).items()}})

        m_r = RidgeForecaster(alpha=10.0).fit(X_tab[tr_idx], y_tr)
        pt_rows.append({"horizon": h, "model": "Ridge", "seed": 0,
                        "val_mae": compute_point_metrics(y_va, m_r.predict(X_tab[va_idx]), va_valid)["mae"],
                        **{f"test_{k}": v for k, v in compute_point_metrics(y_te, m_r.predict(X_tab[te_idx]), te_valid).items()}})

        # Quantile LGBM for CQR/scale
        qm = QuantileLightGBMForecaster(alpha=ccfg["alpha"], **lgb_params, random_state=42).fit(X_tab[tr_idx], y_tr, X_tab[va_idx], y_va)
        q_ct = qm.predict(X_tab[ct_idx])

        cand_ct: dict[str, list[np.ndarray]] = {}
        cand_va_mae: dict[str, list[float]] = {}

        for seed in spec["seeds"]:
            seed_everything(seed)
            m_lgb = LightGBMForecaster(**lgb_params, random_state=seed).fit(X_tab[tr_idx], y_tr, X_tab[va_idx], y_va)
            p_lgb_va, p_lgb_ct, p_lgb_te = m_lgb.predict(X_tab[va_idx]), m_lgb.predict(X_tab[ct_idx]), m_lgb.predict(X_tab[te_idx])

            m_dl = fit_dlinear(X_tr_s, y_tr_s, X_va_s, y_va_s, horizon=h, seed=seed, device=device, epochs=25, batch_size=64, lr=1e-3, patience=5)
            p_dl_va = predict_dlinear(m_dl, X_va_s).ravel() * sc_std + center
            p_dl_ct = predict_dlinear(m_dl, X_ct_s).ravel() * sc_std + center
            p_dl_te = predict_dlinear(m_dl, X_te_s).ravel() * sc_std + center

            m_pt = fit_patchtst(X_tr_s, y_tr_s, X_va_s, y_va_s, horizon=h, target_idx=t_idx, seed=seed, device=device, epochs=25, batch_size=64, lr=1e-3, patience=5)
            p_pt_va = predict_patchtst(m_pt, X_va_s).ravel() * sc_std + center
            p_pt_ct = predict_patchtst(m_pt, X_ct_s).ravel() * sc_std + center
            p_pt_te = predict_patchtst(m_pt, X_te_s).ravel() * sc_std + center

            oof_dl = generate_strict_causal_oof(
                df, split.train_end, h, lookback,
                feature_kwargs=dict(target_col=cfg["target_col"], numeric_cols=exo, wind_dir_col=None, info_level="multi_local"),
                base_model="dlinear", n_folds=3, seed=seed, device=device, epochs=25, batch_size=64, lr=1e-3, patience=5,
            )[tr_idx]

            sb = SimpleBlendForecaster().fit(y_va, p_dl_va, p_lgb_va)
            st = StackingForecaster(**lgb_params, random_state=seed).fit(X_tab[tr_idx], y_tr, oof_dl, X_tab[va_idx], y_va, p_dl_va)
            drh = DRHForecaster(**lgb_params, random_state=seed).fit(X_tab[tr_idx], y_tr, oof_dl, X_tab[va_idx], y_va, p_dl_va)

            bundle = {
                "LightGBM": (p_lgb_va, p_lgb_ct, p_lgb_te),
                "DLinear": (p_dl_va, p_dl_ct, p_dl_te),
                "PatchTST": (p_pt_va, p_pt_ct, p_pt_te),
                "SimpleBlend_dlinear": (sb.predict(p_dl_va, p_lgb_va), sb.predict(p_dl_ct, p_lgb_ct), sb.predict(p_dl_te, p_lgb_te)),
                "Stacking_dlinear": (st.predict(X_tab[va_idx], p_dl_va), st.predict(X_tab[ct_idx], p_dl_ct), st.predict(X_tab[te_idx], p_dl_te)),
                "DRH_dlinear": (drh.predict(X_tab[va_idx], p_dl_va), drh.predict(X_tab[ct_idx], p_dl_ct), drh.predict(X_tab[te_idx], p_dl_te)),
            }
            for mname, (pv, pct, pte) in bundle.items():
                vmae = compute_point_metrics(y_va, pv, va_valid)["mae"]
                tmet = compute_point_metrics(y_te, pte, te_valid)
                pt_rows.append({"horizon": h, "model": mname, "seed": seed, "val_mae": vmae, **{f"test_{k}": v for k, v in tmet.items()}})
                cand_ct.setdefault(mname, []).append(pct)
                cand_va_mae.setdefault(mname, []).append(vmae)

        best_m = min(cand_va_mae, key=lambda k: float(np.mean(cand_va_mae[k])))
        best_pred_ct = np.mean(cand_ct[best_m], axis=0)
        print(f"  [ETTh1-E2 H={h}] Val-selected point predictor: {best_m} (Val MAE={np.mean(cand_va_mae[best_m]):.3f})", flush=True)

        common = dict(
            y_true=y_ct, y_pred=best_pred_ct, is_valid=ct_valid, calib_len=calib_len,
            horizon=h, alpha=ccfg["alpha"], sigma_hat=q_ct["sigma_hat"],
            q_low=q_ct["q_low"], q_high=q_ct["q_high"],
            window_size=ccfg["window_size"], decay_rho=ccfg["decay_rho"],
            gamma=ccfg["aci_gamma_default"], gammas=tuple(ccfg["aci_gammas_grid"]),
            clip_bounds=tuple(ccfg["clip_bounds"]), eps=ccfg["scale_eps"],
            eta=0.1, p=24, refit_every=168,
        )
        outputs = {}
        for m in ("quantile_baseline", "scp", "normalized_scp", "cqr", "adaptive_cqr",
                  "weighted_cp", "aci_raw", "aci_clipped", "agaci", "spci"):
            outputs[m] = run_online_conformal(m, **common)
        for a_sw, b_sw, c_sw in itertools.product((False, True), repeat=3):
            outputs[f"F{int(a_sw)}{int(b_sw)}{int(c_sw)}"] = haci_factorial(a_sw, b_sw, c_sw, **common)

        y_te_ct = y_ct[calib_len:]
        v_te_ct = ct_valid[calib_len:]
        for name, out in outputs.items():
            # Explicitly evaluate both 7d (168h) and 14d (336h) rolling windows on ETTh1's 120d test set
            m168 = compute_interval_metrics(y_te_ct, out["lower"], out["upper"], v_te_ct, ccfg["alpha"],
                                            rolling_window=168, regime_values=y_te_ct, regime_thresholds=reg_thr)
            m336 = compute_interval_metrics(y_te_ct, out["lower"], out["upper"], v_te_ct, ccfg["alpha"],
                                            rolling_window=336, regime_values=y_te_ct, regime_thresholds=reg_thr)
            rec = {
                "horizon": h, "point_model": best_m, "method": name,
                "coverage": m168["coverage"], "coverage_error": m168["coverage_error"],
                "mpiw_finite": m168["mpiw_finite"], "winkler_finite": m168["winkler_finite"],
                "rolling_cov_mae_7d": m168["rolling_cov_mae"], "n_non_overlap_7d": m168["n_non_overlapping_windows"],
                "rolling_cov_mae_14d": m336["rolling_cov_mae"], "n_non_overlap_14d": m336["n_non_overlapping_windows"],
                "cov_extreme": m168["regime_coverage"].get("extreme_top10", np.nan),
                "clip_trigger_rate": out["clip_trigger_rate"], "inf_interval_rate": out["inf_interval_rate"],
            }
            if name.startswith("F"):
                fac_rows.append(rec)
            if not name.startswith("F") or name == "F111":
                cf_rows.append({**rec, "method": "H-ACI" if name == "F111" else name})

        w_haci = winkler_score(y_te_ct, outputs["F111"]["lower"], outputs["F111"]["upper"], ccfg["alpha"])
        pvals, tmp = [], []
        for base in ("scp", "aci_raw", "agaci", "adaptive_cqr", "spci"):
            wb = winkler_score(y_te_ct, outputs[base]["lower"], outputs[base]["upper"], ccfg["alpha"])
            both = v_te_ct & np.isfinite(w_haci) & np.isfinite(wb)
            dm = diebold_mariano_hac(w_haci, wb, both, horizon=h)
            pvals.append(dm["p_value"])
            tmp.append({"horizon": h, "baseline": base, **dm})
        for rec, pa in zip(tmp, holm_bonferroni(pvals)):
            rec["p_holm"] = pa
            dm_rows.append(rec)

    df_pt = pd.DataFrame(pt_rows)
    df_pt.to_csv(out_dir / "etth1_e2_point_per_seed.csv", index=False)
    df_pt.groupby(["horizon", "model"], as_index=False).agg(
        val_mae_mean=("val_mae", "mean"), test_mae_mean=("test_mae", "mean"),
        test_mae_std=("test_mae", "std"), test_rmse_mean=("test_rmse", "mean"),
    ).to_csv(out_dir / "etth1_e2_point_summary.csv", index=False)
    pd.DataFrame(cf_rows).to_csv(out_dir / "etth1_e2_conformal_summary.csv", index=False)
    pd.DataFrame(fac_rows).to_csv(out_dir / "etth1_e2_factorial_2x3.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(out_dir / "etth1_e2_conformal_dm.csv", index=False)


def run_beijing_cross_site(raw_dir, cfg, out_dir):
    print("\n=== [07] Tier-2 Beijing Cross-Site: Replication vs Zero-Shot & Few-Shot Transfer ===", flush=True)
    ccfg = cfg["conformal"]
    lgb_params = dict(cfg["training"]["lgbm_params"])
    lookback = cfg["lookback_window"]
    min_hist = max(lookback - 1, max(cfg["features"]["lags"]))

    # Source station Aotizhongxin using strictly Info-2 (multi_local, ZERO target-station spatial features!)
    src_df = load_beijing_station_df(raw_dir, cfg["primary_station"])
    split = make_beijing_splits(src_df.index, cfg)
    src_builder = CausalFeatureBuilder(
        target_col=cfg["target_col"], numeric_cols=cfg["features"]["exogenous_numeric"],
        wind_dir_col=cfg["features"]["wind_dir_col"], lags=cfg["features"]["lags"],
        rolling_windows=cfg["features"]["rolling_windows"], spatial_lags=(),
        info_level="multi_local",
    ).fit(src_df.iloc[: split.train_end])
    X_src = src_builder.transform(src_df).to_numpy(dtype=np.float32)
    y_src = src_df["target_raw"].to_numpy()
    src_train_y = src_df["target_raw"].iloc[split.train_start : split.train_end].dropna().to_numpy()
    src_reg_thr = (float(np.quantile(src_train_y, 0.50)), float(np.quantile(src_train_y, 0.90)))

    rows = []
    for h in (6, 24):
        tr_idx = supervised_origin_indices(split.train_start, split.train_end, h, min_hist)
        va_idx = supervised_origin_indices(split.val_start, split.val_end, h, min_hist)
        ct_idx = np.arange(split.calib_start, split.test_end - h, dtype=np.int64)
        calib_len = split.test_start - split.calib_start

        # Train source Info-2 point & quantile models strictly on Aotizhongxin
        src_pt_model = LightGBMForecaster(**lgb_params, random_state=42).fit(X_src[tr_idx], y_src[tr_idx + h], X_src[va_idx], y_src[va_idx + h])
        src_q_model = QuantileLightGBMForecaster(alpha=ccfg["alpha"], **lgb_params, random_state=42).fit(X_src[tr_idx], y_src[tr_idx + h], X_src[va_idx], y_src[va_idx + h])
        # Precompute source calibration arrays for Zero-Shot transfer
        src_y_cal = y_src[ct_idx[:calib_len] + h]
        src_p_cal = src_pt_model.predict(X_src[ct_idx[:calib_len]])
        src_q_cal = src_q_model.predict(X_src[ct_idx[:calib_len]])
        src_v_cal = np.isfinite(src_y_cal)

        for station in cfg["cross_site_stations"]:
            tgt_df = load_beijing_station_df(raw_dir, station)
            y_tgt = tgt_df["target_raw"].to_numpy()
            tgt_train_y = tgt_df["target_raw"].iloc[split.train_start : split.train_end].dropna().to_numpy()
            tgt_reg_thr = (float(np.quantile(tgt_train_y, 0.50)), float(np.quantile(tgt_train_y, 0.90)))

            # 1) Cross-Site Replication (train, val, calib, test all on target station)
            rep_builder = CausalFeatureBuilder(
                target_col=cfg["target_col"], numeric_cols=cfg["features"]["exogenous_numeric"],
                wind_dir_col=cfg["features"]["wind_dir_col"], lags=cfg["features"]["lags"],
                rolling_windows=cfg["features"]["rolling_windows"], spatial_lags=(),
                info_level="multi_local",
            ).fit(tgt_df.iloc[: split.train_end])
            X_rep = rep_builder.transform(tgt_df).to_numpy(dtype=np.float32)
            rep_pt = LightGBMForecaster(**lgb_params, random_state=42).fit(X_rep[tr_idx], y_tgt[tr_idx + h], X_rep[va_idx], y_tgt[va_idx + h])
            rep_q = QuantileLightGBMForecaster(alpha=ccfg["alpha"], **lgb_params, random_state=42).fit(X_rep[tr_idx], y_tgt[tr_idx + h], X_rep[va_idx], y_tgt[va_idx + h])
            rep_pred_ct = rep_pt.predict(X_rep[ct_idx])
            rep_q_ct = rep_q.predict(X_rep[ct_idx])
            y_ct_tgt = y_tgt[ct_idx + h]
            v_ct_tgt = np.isfinite(y_ct_tgt)

            # 2) Transfer predictions from frozen Aotizhongxin source model (transformed with source builder!)
            X_tgt_srcspace = src_builder.transform(tgt_df).to_numpy(dtype=np.float32)
            trf_pred_ct = src_pt_model.predict(X_tgt_srcspace[ct_idx])
            trf_q_ct = src_q_model.predict(X_tgt_srcspace[ct_idx])

            regimes = [
                ("replication", y_ct_tgt, rep_pred_ct, v_ct_tgt, rep_q_ct["sigma_hat"], rep_q_ct["q_low"], rep_q_ct["q_high"], tgt_reg_thr),
                ("zero_shot_transfer", np.r_[src_y_cal, y_ct_tgt[calib_len:]], np.r_[src_p_cal, trf_pred_ct[calib_len:]],
                 np.r_[src_v_cal, v_ct_tgt[calib_len:]], np.r_[src_q_cal["sigma_hat"], trf_q_ct["sigma_hat"][calib_len:]],
                 np.r_[src_q_cal["q_low"], trf_q_ct["q_low"][calib_len:]], np.r_[src_q_cal["q_high"], trf_q_ct["q_high"][calib_len:]], src_reg_thr),
                ("few_shot_conformal_adapt", y_ct_tgt, trf_pred_ct, v_ct_tgt, trf_q_ct["sigma_hat"], trf_q_ct["q_low"], trf_q_ct["q_high"], tgt_reg_thr),
            ]
            for mode_name, yc, pc, vc, sc, ql, qh, rthr in regimes:
                pt_m = compute_point_metrics(yc[calib_len:], pc[calib_len:], vc[calib_len:])
                common = dict(
                    y_true=yc, y_pred=pc, is_valid=vc, calib_len=calib_len, horizon=h, alpha=ccfg["alpha"],
                    sigma_hat=sc, q_low=ql, q_high=qh, window_size=ccfg["window_size"], decay_rho=ccfg["decay_rho"],
                    gamma=ccfg["aci_gamma_default"], gammas=tuple(ccfg["aci_gammas_grid"]),
                    clip_bounds=tuple(ccfg["clip_bounds"]), eps=ccfg["scale_eps"], eta=0.1, p=24, refit_every=168,
                )
                for m_cf in ("scp", "cqr", "aci_raw", "agaci", "spci", "H-ACI"):
                    out = haci_factorial(True, True, True, **common) if m_cf == "H-ACI" else run_online_conformal(m_cf, **common)
                    met = compute_interval_metrics(yc[calib_len:], out["lower"], out["upper"], vc[calib_len:], ccfg["alpha"],
                                                   rolling_window=ccfg["rolling_eval_window"],
                                                   regime_values=yc[calib_len:], regime_thresholds=rthr)
                    rows.append({
                        "station": station, "horizon": h, "regime": mode_name, "method": m_cf,
                        "point_mae": pt_m["mae"], "point_rmse": pt_m["rmse"],
                        "coverage": met["coverage"], "rolling_cov_mae": met["rolling_cov_mae"],
                        "cov_extreme": met["regime_coverage"].get("extreme_top10", np.nan),
                        "mpiw_finite": met["mpiw_finite"], "winkler_finite": met["winkler_finite"],
                        "inf_interval_rate": out["inf_interval_rate"],
                    })
            print(f"  [Cross-Site {station} H={h}] Completed replication, zero-shot transfer, few-shot conformal adapt", flush=True)

    pd.DataFrame(rows).to_csv(out_dir / "beijing_cross_site_summary.csv", index=False)


def main() -> None:
    t0 = time.perf_counter()
    root = project_root()
    raw_dir = root / "data" / "raw"
    b_cfg = load_yaml(root / "configs" / "beijing_air.yaml")
    e_cfg = load_yaml(root / "configs" / "etth1.yaml")
    out_dir = root / "results" / "cross_domain"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_etth1_e1(raw_dir, e_cfg, out_dir, device)
    run_etth1_e2(raw_dir, e_cfg, out_dir, device)
    run_beijing_cross_site(raw_dir, b_cfg, out_dir)
    save_json({"meta": {**env_fingerprint(), "beijing_cfg_sha256": dict_sha256(b_cfg), "etth1_cfg_sha256": dict_sha256(e_cfg)},
               "elapsed_sec": time.perf_counter() - t0}, out_dir / "run_meta.json")
    print(f"\n[07_cross_domain] All ETTh1 & Cross-Site experiments done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
