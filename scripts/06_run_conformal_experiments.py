"""Stage 4 (Tier-1): Beijing primary station conformal experiments:
All 11 UQ baselines, full 2^3 factorial matrix, gamma sensitivity, alpha sensitivity,
scale-estimator diagnostics, nonconformity stability, decoupled shift coupling, and winter case study."""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

from ts_conformal.conformal.methods import haci_factorial, run_online_conformal
from ts_conformal.data.preprocessing import load_beijing_station_df
from ts_conformal.data.splits import make_beijing_splits
from ts_conformal.eval.metrics import (
    compute_interval_metrics,
    diebold_mariano_hac,
    holm_bonferroni,
    moving_block_bootstrap_ci,
    nonconformity_stability_metrics,
    winkler_score,
)
from ts_conformal.utils import dict_sha256, env_fingerprint, load_yaml, project_root, save_json


def _select_best_val_point_model(point_summary: pd.DataFrame, horizon: int) -> str:
    sub = point_summary[(point_summary["horizon"] == horizon) & (~point_summary["model"].str.contains("no_physics|no_spatial"))]
    best = sub.sort_values("val_mae_mean").iloc[0]["model"]
    return str(best)


def _load_seed_avg_ct(pred_dir: Path, h: int, model_name: str, seeds: list[int]) -> np.ndarray:
    prefix_map = {
        "LightGBM_multi_full": f"h{h}_LGBM_multi_full",
        "LightGBM_multi_local": f"h{h}_LGBM_multi_local",
        "DLinear_multi_local": f"h{h}_DLinear_multi_local",
        "PatchTST_multi_local": f"h{h}_PatchTST_multi_local",
        "SimpleBlend_dlinear": f"h{h}_SimpleBlend_dlinear",
        "SimpleBlend_patchtst": f"h{h}_SimpleBlend_patchtst",
        "Stacking_dlinear": f"h{h}_Stacking_dlinear",
        "Stacking_patchtst": f"h{h}_Stacking_patchtst",
        "DRH_dlinear": f"h{h}_DRH_dlinear",
        "DRH_patchtst": f"h{h}_DRH_patchtst",
    }
    pref = prefix_map[model_name]
    return np.mean([np.load(pred_dir / f"{pref}_s{s}.npz")["ct"] for s in seeds], axis=0)


def main() -> None:
    t0 = time.perf_counter()
    root = project_root()
    raw_dir = root / "data" / "raw"
    cfg = load_yaml(root / "configs" / "beijing_air.yaml")
    pt_dir = root / "results" / "beijing_point"
    pred_dir = pt_dir / "preds"
    out_dir = root / "results" / "beijing_conformal"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_beijing_station_df(raw_dir, cfg["primary_station"])
    split = make_beijing_splits(df.index, cfg)
    pt_summary = pd.read_csv(pt_dir / "point_summary.csv")
    seeds = cfg["seeds"]
    ccfg = cfg["conformal"]

    # Freeze regime thresholds strictly from Train PM2.5 distribution (NEVER Test!).
    train_y = df["target_raw"].iloc[split.train_start : split.train_end].dropna().to_numpy()
    regime_thresholds = (float(np.quantile(train_y, 0.50)), float(np.quantile(train_y, 0.90)))
    print(f"[06_conformal] Frozen Train PM2.5 regime thresholds: low<{regime_thresholds[0]:.1f}, extreme>={regime_thresholds[1]:.1f}", flush=True)

    main_rows = []
    factorial_rows = []
    gamma_rows = []
    alpha_rows = []
    dm_rows = []
    stability_report = {}
    shift_coupling = {}
    selected_models = {}
    case_study = {}

    for h in cfg["horizons"]:
        best_model = _select_best_val_point_model(pt_summary, h)
        selected_models[str(h)] = best_model
        print(f"\n=== [06_conformal] Horizon H={h} | Frozen Val-selected point predictor: {best_model} ===", flush=True)

        tl = np.load(pred_dir / f"h{h}_timeline.npz")
        ct_idx = tl["ct_idx"]
        y_ct = tl["y_ct"]
        valid_ct = tl["is_valid_ct"].astype(bool)
        calib_len = int(tl["calib_len"])

        y_pred_ct = _load_seed_avg_ct(pred_dir, h, best_model, seeds)
        q10 = np.load(pred_dir / f"h{h}_QuantileLGBM_q10.npz")
        sigma_hat = q10["sigma_hat_ct"]
        q_low = q10["q_low_ct"]
        q_high = q10["q_high_ct"]

        y_te = y_ct[calib_len:]
        valid_te = valid_ct[calib_len:]
        ts_te = df.index[ct_idx[calib_len:] + h]
        test_target_for_regime = y_te

        # Scale estimator diagnostic on Test (Spearman correlation between |e_t| and sigma_hat_t)
        abs_err_te = np.abs(y_te - y_pred_ct[calib_len:])
        sig_te = sigma_hat[calib_len:]
        sp_r, sp_p = spearmanr(abs_err_te[valid_te], sig_te[valid_te])

        common = dict(
            y_true=y_ct, y_pred=y_pred_ct, is_valid=valid_ct, calib_len=calib_len,
            horizon=h, alpha=ccfg["alpha"], sigma_hat=sigma_hat, q_low=q_low, q_high=q_high,
            window_size=ccfg["window_size"], decay_rho=ccfg["decay_rho"],
            gamma=ccfg["aci_gamma_default"], gammas=tuple(ccfg["aci_gammas_grid"]),
            clip_bounds=tuple(ccfg["clip_bounds"]), eps=ccfg["scale_eps"],
            eta=0.1, p=24, refit_every=168,
        )

        # 1. All 10 baselines + full H-ACI (F111) + full 2^3 factorial
        outputs = {}
        for m in ("quantile_baseline", "scp", "normalized_scp", "cqr", "adaptive_cqr",
                  "weighted_cp", "aci_raw", "aci_clipped", "agaci", "spci"):
            outputs[m] = run_online_conformal(m, **common)

        for a_sw, b_sw, c_sw in itertools.product((False, True), repeat=3):
            tag = f"F{int(a_sw)}{int(b_sw)}{int(c_sw)}"
            outputs[tag] = haci_factorial(a_sw, b_sw, c_sw, **common)

        for name, out in outputs.items():
            met = compute_interval_metrics(
                y_te, out["lower"], out["upper"], valid_te, ccfg["alpha"],
                rolling_window=ccfg["rolling_eval_window"],
                regime_values=test_target_for_regime, regime_thresholds=regime_thresholds,
            )
            cov_ci = moving_block_bootstrap_ci(
                ((out["lower"] <= y_te) & (y_te <= out["upper"])).astype(float),
                valid_te, block_len=ccfg["bootstrap_block_len"], n_reps=ccfg["bootstrap_reps"], seed=42,
            )
            rec = {
                "horizon": h, "point_model": best_model, "method": name,
                "coverage": met["coverage"], "cov_ci_low": cov_ci["ci_low"], "cov_ci_high": cov_ci["ci_high"],
                "coverage_error": met["coverage_error"],
                "mpiw_finite": met["mpiw_finite"], "winkler_finite": met["winkler_finite"],
                "rolling_cov_mae": met["rolling_cov_mae"], "rolling_cov_max_dev": met["rolling_cov_max_dev"],
                "n_non_overlapping_windows": met["n_non_overlapping_windows"],
                "cov_low": met["regime_coverage"].get("low", np.nan),
                "cov_mid": met["regime_coverage"].get("mid", np.nan),
                "cov_extreme": met["regime_coverage"].get("extreme_top10", np.nan),
                "clip_trigger_rate": out["clip_trigger_rate"],
                "inf_interval_rate": out["inf_interval_rate"],
                "empty_interval_rate": out["empty_interval_rate"],
                "n_valid": met["n_valid"],
            }
            if name.startswith("F"):
                factorial_rows.append(rec)
            if not name.startswith("F") or name == "F111":
                main_rows.append({**rec, "method": "H-ACI" if name == "F111" else name})
            if name in ("scp", "normalized_scp", "cqr", "adaptive_cqr", "aci_raw", "agaci", "spci", "F111"):
                print(
                    f"  [{name:15s}] Cov={met['coverage']:.3f} | RollMAE={met['rolling_cov_mae']:.3f} | "
                    f"ExtCov={met['regime_coverage'].get('extreme_top10', np.nan):.3f} | "
                    f"MPIW={met['mpiw_finite']:.1f} | Winkler={met['winkler_finite']:.1f} | "
                    f"Inf={out['inf_interval_rate']:.3f} Clip={out['clip_trigger_rate']:.3f}",
                    flush=True,
                )

        # 2. Pre-registered DM-HAC + Holm + Moving Block Bootstrap on Winkler Score (H-ACI vs primary baselines)
        w_haci = winkler_score(y_te, outputs["F111"]["lower"], outputs["F111"]["upper"], ccfg["alpha"])
        comp_bases = ["scp", "normalized_scp", "cqr", "adaptive_cqr", "aci_raw", "aci_clipped", "agaci", "spci"]
        pvals, tmp_dm = [], []
        for base in comp_bases:
            wb = winkler_score(y_te, outputs[base]["lower"], outputs[base]["upper"], ccfg["alpha"])
            both = valid_te & np.isfinite(w_haci) & np.isfinite(wb)
            dm = diebold_mariano_hac(w_haci, wb, both, horizon=h)
            ci = moving_block_bootstrap_ci(w_haci - wb, both, block_len=ccfg["bootstrap_block_len"],
                                           n_reps=ccfg["bootstrap_reps"], seed=42)
            pvals.append(dm["p_value"])
            tmp_dm.append({"horizon": h, "baseline": base, **dm,
                           "mbb_mean": ci["mean"], "mbb_ci_low": ci["ci_low"], "mbb_ci_high": ci["ci_high"]})
        for rec, pa in zip(tmp_dm, holm_bonferroni(pvals)):
            rec["p_holm"] = pa
            dm_rows.append(rec)

        # 3. Nonconformity score stability before (raw |e|) vs after (normalized |e|/(sigma+eps))
        seasons = np.array(["Winter" if m in (12, 1, 2) else ("Spring" if m in (3, 4, 5) else ("Summer" if m in (6, 7, 8) else "Autumn"))
                            for m in ts_te.month])
        raw_out, norm_out = outputs["F011"], outputs["F111"]
        stab_raw = nonconformity_stability_metrics(
            raw_out["norm_scores_calib"], {s: raw_out["norm_scores_test"][seasons == s] for s in ("Spring", "Summer", "Autumn", "Winter")}
        )
        stab_norm = nonconformity_stability_metrics(
            norm_out["norm_scores_calib"], {s: norm_out["norm_scores_test"][seasons == s] for s in ("Spring", "Summer", "Autumn", "Winter")}
        )
        stability_report[str(h)] = {
            "scale_spearman_r": float(sp_r), "scale_spearman_p": float(sp_p),
            "raw_scores_stability": stab_raw, "normalized_scores_stability": stab_norm,
        }

        # 4. Single-gamma sensitivity scan vs H-ACI expert aggregation
        for g in (0.002, 0.005, 0.01, 0.02, 0.05, 0.10):
            for mode in ("aci_raw", "aci_clipped", "norm_decay_single"):
                if mode == "norm_decay_single":
                    out_g = haci_factorial(True, True, False, **{**common, "gamma": g})
                else:
                    out_g = run_online_conformal(mode, **{**common, "gamma": g})
                met_g = compute_interval_metrics(
                    y_te, out_g["lower"], out_g["upper"], valid_te, ccfg["alpha"],
                    rolling_window=ccfg["rolling_eval_window"],
                    regime_values=test_target_for_regime, regime_thresholds=regime_thresholds,
                )
                gamma_rows.append({
                    "horizon": h, "mode": mode, "gamma": g,
                    "coverage": met_g["coverage"], "rolling_cov_mae": met_g["rolling_cov_mae"],
                    "winkler_finite": met_g["winkler_finite"], "mpiw_finite": met_g["mpiw_finite"],
                    "inf_interval_rate": out_g["inf_interval_rate"], "clip_trigger_rate": out_g["clip_trigger_rate"],
                })

        # 5. Alpha sensitivity (0.05 and 0.20) for H=6 and H=24
        if h in (6, 24):
            for a_sens in ccfg["sensitivity_alphas"]:
                q_sens = np.load(pred_dir / f"h{h}_QuantileLGBM_q{int(round(a_sens * 100)):02d}.npz")
                c_sens = {**common, "alpha": a_sens, "q_low": q_sens["q_low_ct"], "q_high": q_sens["q_high_ct"],
                          "sigma_hat": q_sens["sigma_hat_ct"]}
                for m_s in ("scp", "cqr", "adaptive_cqr", "aci_raw", "agaci", "spci", "H-ACI"):
                    out_s = haci_factorial(True, True, True, **c_sens) if m_s == "H-ACI" else run_online_conformal(m_s, **c_sens)
                    met_s = compute_interval_metrics(
                        y_te, out_s["lower"], out_s["upper"], valid_te, a_sens,
                        rolling_window=ccfg["rolling_eval_window"],
                        regime_values=test_target_for_regime, regime_thresholds=regime_thresholds,
                    )
                    alpha_rows.append({
                        "horizon": h, "alpha": a_sens, "nominal": 1 - a_sens, "method": m_s,
                        "coverage": met_s["coverage"], "rolling_cov_mae": met_s["rolling_cov_mae"],
                        "cov_extreme": met_s["regime_coverage"].get("extreme_top10", np.nan),
                        "mpiw_finite": met_s["mpiw_finite"], "winkler_finite": met_s["winkler_finite"],
                        "inf_interval_rate": out_s["inf_interval_rate"],
                    })

        # 6. Decoupled shift coupling & winter severe haze case study (H=6)
        if h == 6:
            # Monthly decoupled shifts: P(X) via TEMP/WSPM, P(Y) via PM2.5, P(Y-Yhat) via |resid|
            tr_df = df.iloc[split.train_start : split.train_end]
            te_months = ts_te.to_period("M")
            monthly_recs = []
            # Reference calibration |resid|
            calib_res = np.abs(y_ct[: calib_len - h] - y_pred_ct[: calib_len - h])
            calib_res = calib_res[np.isfinite(calib_res)]
            for month in sorted(te_months.unique()):
                mask = (te_months == month) & valid_te
                idx_orig = ct_idx[calib_len:][mask]
                sub_df = df.iloc[idx_orig]
                px_temp = wasserstein_distance(tr_df["TEMP"].dropna(), sub_df["TEMP"].dropna())
                px_wspm = wasserstein_distance(tr_df["WSPM"].dropna(), sub_df["WSPM"].dropna())
                py_shift = wasserstein_distance(train_y, y_te[mask])
                pres_shift = wasserstein_distance(calib_res, abs_err_te[mask])
                scp_cov = float(np.mean((outputs["scp"]["lower"][mask] <= y_te[mask]) & (y_te[mask] <= outputs["scp"]["upper"][mask])))
                haci_cov = float(np.mean((outputs["F111"]["lower"][mask] <= y_te[mask]) & (y_te[mask] <= outputs["F111"]["upper"][mask])))
                haci_w = float(np.mean(outputs["F111"]["upper"][mask] - outputs["F111"]["lower"][mask]))
                aci_w = float(np.mean(outputs["aci_clipped"]["upper"][mask] - outputs["aci_clipped"]["lower"][mask]))
                monthly_recs.append({
                    "month": str(month), "n_valid": int(mask.sum()),
                    "px_temp_w1": float(px_temp), "px_wspm_w1": float(px_wspm),
                    "py_pm25_w1": float(py_shift), "presid_w1": float(pres_shift),
                    "mae": float(abs_err_te[mask].mean()),
                    "scp_cov": scp_cov, "haci_cov": haci_cov,
                    "haci_mpiw": haci_w, "aci_clipped_mpiw": aci_w,
                })
            # Daily rolling coupling (Spearman + lag correlation + MBB CI)
            daily_df = pd.DataFrame({
                "ts": ts_te, "abs_err": abs_err_te, "valid": valid_te,
                "haci_width": outputs["F111"]["upper"] - outputs["F111"]["lower"],
                "scp_miss": (~((outputs["scp"]["lower"] <= y_te) & (y_te <= outputs["scp"]["upper"]))).astype(float),
                "pm25": y_te,
                "wspm": df["WSPM"].iloc[ct_idx[calib_len:]].to_numpy(),
            }).set_index("ts")
            daily_agg = daily_df[daily_df["valid"]].resample("D").mean().dropna()
            r_err_w, p_err_w = spearmanr(daily_agg["abs_err"], daily_agg["haci_width"])
            r_pm_w, p_pm_w = spearmanr(daily_agg["pm25"], daily_agg["haci_width"])
            lag_corr = {
                str(lag): float(spearmanr(daily_agg["abs_err"].iloc[max(0, lag):len(daily_agg)+min(0, lag)],
                                          daily_agg["haci_width"].iloc[max(0, -lag):len(daily_agg)+min(0, -lag)]).statistic)
                for lag in (-3, -2, -1, 0, 1, 2, 3)
            }
            shift_coupling = {
                "horizon": 6,
                "monthly": monthly_recs,
                "daily_spearman_err_vs_haci_width": {"r": float(r_err_w), "p": float(p_err_w)},
                "daily_spearman_pm25_vs_haci_width": {"r": float(r_pm_w), "p": float(p_pm_w)},
                "daily_lag_spearman_err_to_width": lag_corr,
            }

            # Save winter extreme haze episode (2016-12-15 to 2016-12-26) for Case Study figure
            cs_mask = (ts_te >= "2016-12-15") & (ts_te <= "2016-12-26 23:00:00")
            cs_orig = ct_idx[calib_len:][cs_mask]
            case_study = {
                "timestamps": [str(t) for t in ts_te[cs_mask]],
                "y_true": y_te[cs_mask].tolist(),
                "y_pred": y_pred_ct[calib_len:][cs_mask].tolist(),
                "wspm": df["WSPM"].iloc[cs_orig].tolist(),
                "temp": df["TEMP"].iloc[cs_orig].tolist(),
                "sigma_hat": sig_te[cs_mask].tolist(),
                "methods": {
                    k: {"lower": outputs[k]["lower"][cs_mask].tolist(),
                        "upper": outputs[k]["upper"][cs_mask].tolist()}
                    for k in ("scp", "aci_clipped", "agaci", "spci", "F111")
                },
            }
            # Also save full test rolling coverage traces for Drift Coupling figure
            full_traces = {
                "timestamps": [str(t) for t in ts_te],
                "is_valid": valid_te.tolist(),
                "y_true": y_te.tolist(),
                "y_pred": y_pred_ct[calib_len:].tolist(),
                "methods": {
                    k: {"lower": outputs[k]["lower"].tolist(),
                        "upper": outputs[k]["upper"].tolist(),
                        "alpha_trace": outputs[k]["alpha_trace"].tolist()}
                    for k in ("scp", "cqr", "aci_raw", "aci_clipped", "agaci", "spci", "F111")
                },
            }
            save_json(full_traces, out_dir / "h6_full_traces.json")

    pd.DataFrame(main_rows).to_csv(out_dir / "conformal_main_summary.csv", index=False)
    pd.DataFrame(factorial_rows).to_csv(out_dir / "conformal_factorial_2x3.csv", index=False)
    pd.DataFrame(gamma_rows).to_csv(out_dir / "conformal_gamma_sensitivity.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(out_dir / "conformal_alpha_sensitivity.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(out_dir / "conformal_dm_tests.csv", index=False)
    save_json({
        "meta": {**env_fingerprint(), "config_sha256": dict_sha256(cfg)},
        "selected_point_models": selected_models,
        "regime_thresholds_train_frozen": regime_thresholds,
        "stability_and_scale_diagnostics": stability_report,
        "shift_coupling_h6": shift_coupling,
        "case_study_h6": case_study,
        "elapsed_sec": time.perf_counter() - t0,
    }, out_dir / "conformal_diagnostics.json")
    print(f"\n[06_conformal] Finished all Beijing conformal experiments in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
