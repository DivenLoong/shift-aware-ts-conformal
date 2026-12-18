"""Stage 4 (Tier-1): Beijing primary station point forecasting matrix with strict info alignment,
checkpoint resume, DM-HAC + Holm + Moving Block Bootstrap tests, and TreeSHAP mechanism export."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ts_conformal.data.preprocessing import (
    CausalFeatureBuilder,
    build_sequence_windows,
    fit_transform_seq_scaler,
    load_beijing_station_df,
)
from ts_conformal.data.splits import make_beijing_splits, supervised_origin_indices
from ts_conformal.eval.metrics import (
    compute_point_metrics,
    diebold_mariano_hac,
    holm_bonferroni,
    moving_block_bootstrap_ci,
)
from ts_conformal.models.baselines import (
    LightGBMForecaster,
    PersistenceNaive,
    QuantileLightGBMForecaster,
    RidgeForecaster,
    SeasonalNaive24,
)
from ts_conformal.models.dlinear import fit_dlinear, predict_dlinear
from ts_conformal.models.drh import (
    DRHForecaster,
    SimpleBlendForecaster,
    StackingForecaster,
    generate_strict_causal_oof,
)
from ts_conformal.models.patchtst import fit_patchtst, predict_patchtst
from ts_conformal.utils import dict_sha256, env_fingerprint, load_yaml, project_root, save_json, seed_everything


def _load_or_run_npz(path: Path, fn):
    done = path.with_suffix(".done")
    if path.exists() and done.exists():
        return dict(np.load(path, allow_pickle=False))
    t0 = time.perf_counter()
    arrs = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrs)
    done.write_text(f"elapsed={time.perf_counter() - t0:.2f}s\n", encoding="utf-8")
    return arrs


def main() -> None:
    t_all = time.perf_counter()
    root = project_root()
    raw_dir = root / "data" / "raw"
    cfg = load_yaml(root / "configs" / "beijing_air.yaml")
    out_dir = root / "results" / "beijing_point"
    pred_dir = out_dir / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_beijing_station_df(raw_dir, cfg["primary_station"])
    neighbors = {s: load_beijing_station_df(raw_dir, s) for s in cfg["spatial_neighbors"]}
    split = make_beijing_splits(df.index, cfg)
    lookback = cfg["lookback_window"]
    min_hist = max(lookback - 1, max(cfg["features"]["lags"]))
    y_raw = df["target_raw"].to_numpy()
    seeds = cfg["seeds"]
    lgb_params = dict(cfg["training"]["lgbm_params"])

    # Pre-build tabular features for each info_level (strictly fit on Train only!)
    feat_specs = {
        "multi_local": dict(info_level="multi_local", nb_tr=None, nb_full=None),
        "multi_full": dict(info_level="multi_full", nb_tr={k: v.iloc[: split.train_end] for k, v in neighbors.items()}, nb_full=neighbors),
        "no_physics": dict(info_level="no_physics", nb_tr={k: v.iloc[: split.train_end] for k, v in neighbors.items()}, nb_full=neighbors),
        "no_spatial": dict(info_level="no_spatial", nb_tr=None, nb_full=None),
    }
    tab_feats: dict[str, tuple[np.ndarray, list[str]]] = {}
    for lvl, sp_info in feat_specs.items():
        b = CausalFeatureBuilder(
            target_col=cfg["target_col"],
            numeric_cols=cfg["features"]["exogenous_numeric"],
            wind_dir_col=cfg["features"]["wind_dir_col"],
            lags=cfg["features"]["lags"],
            rolling_windows=cfg["features"]["rolling_windows"],
            spatial_lags=cfg["features"]["spatial_lags"],
            info_level=sp_info["info_level"],
        ).fit(df.iloc[: split.train_end], sp_info["nb_tr"])
        fdf = b.transform(df, sp_info["nb_full"])
        tab_feats[lvl] = (fdf.to_numpy(dtype=np.float32), list(fdf.columns))

    # Pre-build sequence matrices (strictly fit on Train only!)
    # Filter sequence inputs to continuous physical channels (drop sparse binary is_missing/staleness masks)
    # so DLinear and PatchTST operate on clean continuous channels without overfitting sparse flags.
    seq_mats = {}
    for lvl in ("uni_lag", "multi_local"):
        sb = CausalFeatureBuilder(
            target_col=cfg["target_col"],
            numeric_cols=cfg["features"]["exogenous_numeric"],
            wind_dir_col=cfg["features"]["wind_dir_col"],
            lags=(0,),
            rolling_windows=(),
            spatial_lags=(),
            info_level=lvl,
        ).fit(df.iloc[: split.train_end])
        sdf = sb.transform(df)
        keep_cols = [c for c in sdf.columns if not (c.startswith("is_missing_") or c.startswith("staleness_"))]
        sdf = sdf[keep_cols]
        mat, sc = fit_transform_seq_scaler(sdf.to_numpy(), split.train_end)
        t_idx = sdf.columns.get_loc(cfg["target_col"])
        seq_mats[lvl] = (mat, float(sc.mean_[t_idx]), float(sc.scale_[t_idx]), t_idx)

    # Causal target series for naive baselines
    y_causal_full = tab_feats["multi_local"][0][:, tab_feats["multi_local"][1].index(cfg["target_col"])]

    per_seed_rows = []
    dm_rows = []
    shap_export = {}

    for h in cfg["horizons"]:
        print(f"\n=== [05_point] Beijing Aotizhongxin Horizon H={h} (device={device}) ===", flush=True)
        tr_idx = supervised_origin_indices(split.train_start, split.train_end, h, min_hist)
        va_idx = supervised_origin_indices(split.val_start, split.val_end, h, min_hist)
        ca_idx = supervised_origin_indices(split.calib_start, split.calib_end, h, min_hist)
        te_idx = supervised_origin_indices(split.test_start, split.test_end, h, min_hist)
        # Timeline indices for conformal: contiguous [calib_start : test_end - h)
        ct_idx = np.arange(split.calib_start, split.test_end - h, dtype=np.int64)

        y_tr, y_va, y_te = y_raw[tr_idx + h], y_raw[va_idx + h], y_raw[te_idx + h]
        va_valid, te_valid = np.isfinite(y_va), np.isfinite(y_te)

        # Save timeline metadata for stage 06
        np.savez_compressed(
            pred_dir / f"h{h}_timeline.npz",
            tr_idx=tr_idx, va_idx=va_idx, ca_idx=ca_idx, te_idx=te_idx, ct_idx=ct_idx,
            y_va=y_va, y_te=y_te, y_ct=y_raw[ct_idx + h],
            is_valid_ct=np.isfinite(y_raw[ct_idx + h]),
            calib_len=np.array(split.test_start - split.calib_start),
        )

        # Helper to record metrics
        model_preds_te: dict[str, dict[int, np.ndarray]] = {}
        model_preds_va: dict[str, dict[int, np.ndarray]] = {}

        def record(name: str, info_lvl: str, seed: int, pred_va: np.ndarray, pred_te: np.ndarray, extra: dict | None = None):
            m_va = compute_point_metrics(y_va, pred_va, va_valid)
            m_te = compute_point_metrics(y_te, pred_te, te_valid)
            row = {
                "horizon": h, "model": name, "info_level": info_lvl, "seed": seed,
                "val_mae": m_va["mae"], "val_rmse": m_va["rmse"],
                "test_mae": m_te["mae"], "test_rmse": m_te["rmse"],
                "test_smape": m_te["smape"], "test_r2": m_te["r2"],
                "n_valid_test": m_te["n_valid"],
            }
            if extra:
                row.update(extra)
            per_seed_rows.append(row)
            model_preds_te.setdefault(name, {})[seed] = pred_te
            model_preds_va.setdefault(name, {})[seed] = pred_va
            print(f"  [{name:24s} | s={seed}] Val MAE={m_va['mae']:.2f} | Test MAE={m_te['mae']:.2f}, RMSE={m_te['rmse']:.2f}", flush=True)

        # Deterministic baselines (seed=0)
        for bname, bobj in (("PersistenceNaive", PersistenceNaive()), ("SeasonalNaive24", SeasonalNaive24())):
            res = _load_or_run_npz(pred_dir / f"h{h}_{bname}.npz", lambda o=bobj: dict(
                val=o.predict(y_causal_full, va_idx, h),
                ct=o.predict(y_causal_full, ct_idx, h),
                test=o.predict(y_causal_full, te_idx, h),
            ))
            record(bname, "Info-1", 0, res["val"], res["test"])

        for lvl, tag in (("multi_local", "Info-2"), ("multi_full", "Info-3")):
            X_all, _ = tab_feats[lvl]
            res = _load_or_run_npz(pred_dir / f"h{h}_Ridge_{lvl}.npz", lambda X=X_all: (
                lambda m: dict(val=m.predict(X[va_idx]), ct=m.predict(X[ct_idx]), test=m.predict(X[te_idx]))
            )(RidgeForecaster(alpha=10.0).fit(X[tr_idx], y_tr)))
            record(f"Ridge_{lvl}", tag, 0, res["val"], res["test"])

        # Quantile LightGBM (multi_full, needed by CQR / Adaptive-CQR / H-ACI local scale; cover alphas 0.05, 0.10, 0.20)
        X_full, cols_full = tab_feats["multi_full"]
        for alpha_q in (0.10, 0.05, 0.20):
            q_tag = f"q{int(round(alpha_q * 100)):02d}"
            _load_or_run_npz(pred_dir / f"h{h}_QuantileLGBM_{q_tag}.npz", lambda a=alpha_q: (
                lambda qm: {
                    f"{k}_{seg}": v
                    for seg, idx in (("val", va_idx), ("ct", ct_idx), ("test", te_idx))
                    for k, v in qm.predict(X_full[idx]).items()
                }
            )(QuantileLightGBMForecaster(alpha=a, **lgb_params, random_state=42).fit(X_full[tr_idx], y_tr, X_full[va_idx], y_va)))
        print(f"  [QuantileLGBM] Cached quantiles for alphas (0.10, 0.05, 0.20)", flush=True)

        # Multi-seed ML & Deep models
        for seed in seeds:
            seed_everything(seed)
            # LightGBM multi_local & multi_full
            for lvl, tag in (("multi_local", "Info-2"), ("multi_full", "Info-3")):
                X_all, _ = tab_feats[lvl]
                res = _load_or_run_npz(pred_dir / f"h{h}_LGBM_{lvl}_s{seed}.npz", lambda X=X_all, sd=seed: (
                    lambda m: dict(val=m.predict(X[va_idx]), ct=m.predict(X[ct_idx]), test=m.predict(X[te_idx]))
                )(LightGBMForecaster(**lgb_params, random_state=sd).fit(X[tr_idx], y_tr, X[va_idx], y_va)))
                record(f"LightGBM_{lvl}", tag, seed, res["val"], res["test"])

            # DLinear & PatchTST (Info-1 uni_lag & Info-2 multi_local)
            deep_cache = {}
            for lvl, tag in (("uni_lag", "Info-1"), ("multi_local", "Info-2")):
                mat, center, sc_std, t_idx = seq_mats[lvl]
                y_norm = (y_raw - center) / sc_std
                X_tr_s, y_tr_s, _ = build_sequence_windows(mat, y_norm, tr_idx, lookback, h)
                X_va_s, y_va_s, _ = build_sequence_windows(mat, y_norm, va_idx, lookback, h)
                X_ct_s, _, _ = build_sequence_windows(mat, y_norm, ct_idx, lookback, h)
                X_te_s, _, _ = build_sequence_windows(mat, y_norm, te_idx, lookback, h)
                t_kw = dict(
                    epochs=cfg["training"]["deep_epochs"], batch_size=cfg["training"]["deep_batch_size"],
                    lr=cfg["training"]["deep_lr"], patience=cfg["training"]["deep_patience"],
                )

                dl_res = _load_or_run_npz(pred_dir / f"h{h}_DLinear_{lvl}_s{seed}.npz", lambda sd=seed: (
                    lambda m: dict(
                        val=predict_dlinear(m, X_va_s).ravel() * sc_std + center,
                        ct=predict_dlinear(m, X_ct_s).ravel() * sc_std + center,
                        test=predict_dlinear(m, X_te_s).ravel() * sc_std + center,
                    )
                )(fit_dlinear(X_tr_s, y_tr_s, X_va_s, y_va_s, horizon=h, seed=sd, device=device, **t_kw)))
                record(f"DLinear_{lvl}", tag, seed, dl_res["val"], dl_res["test"])
                deep_cache[f"dlinear_{lvl}"] = dl_res

                pt_res = _load_or_run_npz(pred_dir / f"h{h}_PatchTST_{lvl}_s{seed}.npz", lambda sd=seed, ti=t_idx, fus=(lvl == "multi_local"): (
                    lambda m: dict(
                        val=predict_patchtst(m, X_va_s).ravel() * sc_std + center,
                        ct=predict_patchtst(m, X_ct_s).ravel() * sc_std + center,
                        test=predict_patchtst(m, X_te_s).ravel() * sc_std + center,
                    )
                )(fit_patchtst(X_tr_s, y_tr_s, X_va_s, y_va_s, horizon=h, target_idx=ti, fusion=fus, seed=sd, device=device, **t_kw)))
                record(f"PatchTST_{lvl}", tag, seed, pt_res["val"], pt_res["test"])
                deep_cache[f"patchtst_{lvl}"] = pt_res

            # Hybrid controls on Info-3: SimpleBlend, Stacking, DRH (for both DLinear & PatchTST base)
            lgb_full_res = dict(np.load(pred_dir / f"h{h}_LGBM_multi_full_s{seed}.npz"))
            for base_name in ("dlinear", "patchtst"):
                base_res = deep_cache[f"{base_name}_multi_local"]
                # SimpleBlend
                sb_res = _load_or_run_npz(pred_dir / f"h{h}_SimpleBlend_{base_name}_s{seed}.npz", lambda br=base_res, lr=lgb_full_res: (
                    lambda m: dict(
                        val=m.predict(br["val"], lr["val"]),
                        ct=m.predict(br["ct"], lr["ct"]),
                        test=m.predict(br["test"], lr["test"]),
                        w=np.array(m.w),
                    )
                )(SimpleBlendForecaster().fit(y_va, br["val"], lr["val"])))
                record(f"SimpleBlend_{base_name}", "Info-3", seed, sb_res["val"], sb_res["test"], {"blend_w": float(sb_res["w"])})

                # Strict fold-independent causal OOF
                oof_res = _load_or_run_npz(pred_dir / f"h{h}_OOF_{base_name}_s{seed}.npz", lambda bn=base_name, sd=seed: dict(
                    oof=generate_strict_causal_oof(
                        df, split.train_end, h, lookback,
                        feature_kwargs=dict(
                            target_col=cfg["target_col"],
                            numeric_cols=cfg["features"]["exogenous_numeric"],
                            wind_dir_col=cfg["features"]["wind_dir_col"],
                            info_level="multi_local",
                        ),
                        base_model=bn,
                        n_folds=cfg["training"]["oof_folds"],
                        min_train_frac=cfg["training"]["oof_min_train_frac"],
                        inner_val_frac=cfg["training"]["oof_inner_val_frac"],
                        seed=sd, device=device,
                        epochs=cfg["training"]["deep_epochs"], batch_size=cfg["training"]["deep_batch_size"],
                        lr=cfg["training"]["deep_lr"], patience=cfg["training"]["deep_patience"],
                    )
                ))
                oof_tr = oof_res["oof"][tr_idx]

                # Stacking (OOF base + Info-3 -> LGBM)
                st_res = _load_or_run_npz(pred_dir / f"h{h}_Stacking_{base_name}_s{seed}.npz", lambda br=base_res, otr=oof_tr, sd=seed: (
                    lambda m: dict(
                        val=m.predict(X_full[va_idx], br["val"]),
                        ct=m.predict(X_full[ct_idx], br["ct"]),
                        test=m.predict(X_full[te_idx], br["test"]),
                    )
                )(StackingForecaster(**lgb_params, random_state=sd).fit(X_full[tr_idx], y_tr, otr, X_full[va_idx], y_va, br["val"])))
                record(f"Stacking_{base_name}", "Info-3", seed, st_res["val"], st_res["test"])

                # DRH (base + lambda * resid_lgbm)
                drh_res = _load_or_run_npz(pred_dir / f"h{h}_DRH_{base_name}_s{seed}.npz", lambda br=base_res, otr=oof_tr, sd=seed: (
                    lambda m: dict(
                        val=m.predict(X_full[va_idx], br["val"]),
                        ct=m.predict(X_full[ct_idx], br["ct"]),
                        test=m.predict(X_full[te_idx], br["test"]),
                        lambda_star=np.array(m.lambda_star),
                    )
                )(DRHForecaster(**lgb_params, random_state=sd).fit(X_full[tr_idx], y_tr, otr, X_full[va_idx], y_va, br["val"])))
                record(f"DRH_{base_name}", "Info-3", seed, drh_res["val"], drh_res["test"], {"lambda_star": float(drh_res["lambda_star"])})

            # DRH feature ablations (no_physics, no_spatial) using dlinear base
            base_dl = deep_cache["dlinear_multi_local"]
            oof_dl_tr = np.load(pred_dir / f"h{h}_OOF_dlinear_s{seed}.npz")["oof"][tr_idx]
            for abl_lvl in ("no_physics", "no_spatial"):
                X_abl, _ = tab_feats[abl_lvl]
                abl_res = _load_or_run_npz(pred_dir / f"h{h}_DRH_dlinear_{abl_lvl}_s{seed}.npz", lambda X=X_abl, sd=seed: (
                    lambda m: dict(
                        val=m.predict(X[va_idx], base_dl["val"]),
                        ct=m.predict(X[ct_idx], base_dl["ct"]),
                        test=m.predict(X[te_idx], base_dl["test"]),
                        lambda_star=np.array(m.lambda_star),
                    )
                )(DRHForecaster(**lgb_params, random_state=sd).fit(X[tr_idx], y_tr, oof_dl_tr, X[va_idx], y_va, base_dl["val"])))
                record(f"DRH_dlinear_{abl_lvl}", abl_lvl, seed, abl_res["val"], abl_res["test"], {"lambda_star": float(abl_res["lambda_star"])})

        # TreeSHAP mechanism comparison at H=6 (seed=42): LightGBM_multi_full vs DRH_dlinear residual model
        if h == 6:
            import shap

            print("  [05_point] Computing TreeSHAP feature attribution at H=6 (LGBM vs DRH residual) ...", flush=True)
            rng = np.random.default_rng(42)
            valid_te_pos = np.flatnonzero(te_valid)
            sample_pos = rng.choice(valid_te_pos, size=min(1500, len(valid_te_pos)), replace=False)
            X_shap = X_full[te_idx[sample_pos]]

            m_lgb = LightGBMForecaster(**lgb_params, random_state=42).fit(X_full[tr_idx], y_tr, X_full[va_idx], y_va)
            sv_lgb = np.abs(shap.TreeExplainer(m_lgb.model).shap_values(X_shap)).mean(axis=0)

            oof_dl_42 = np.load(pred_dir / f"h{h}_OOF_dlinear_s42.npz")["oof"][tr_idx]
            dl_va_42 = np.load(pred_dir / f"h{h}_DLinear_multi_local_s42.npz")["val"]
            m_drh = DRHForecaster(**lgb_params, random_state=42).fit(X_full[tr_idx], y_tr, oof_dl_42, X_full[va_idx], y_va, dl_va_42)
            sv_drh = np.abs(shap.TreeExplainer(m_drh.model.model).shap_values(X_shap)).mean(axis=0)

            shap_export = {
                "horizon": h,
                "n_samples": len(sample_pos),
                "feature_names": cols_full,
                "lgbm_mean_abs_shap": sv_lgb.tolist(),
                "drh_resid_mean_abs_shap": sv_drh.tolist(),
            }
            save_json(shap_export, out_dir / "shap_h6_comparison.json")

        # Pre-registered DM-HAC + Holm + Moving Block Bootstrap tests (NO pooling 3 seeds as 3N!)
        # Compare DRH_dlinear (and DRH_patchtst) against LightGBM_multi_full, Stacking, SimpleBlend, DLinear, PatchTST
        # Using seed-averaged ensemble prediction + per-seed pass count.
        def _ens(name: str) -> np.ndarray:
            return np.mean([model_preds_te[name][s] for s in seeds], axis=0)

        for drh_name, base_short in (("DRH_dlinear", "dlinear"), ("DRH_patchtst", "patchtst")):
            drh_ens = _ens(drh_name)
            comps = [
                "LightGBM_multi_full",
                f"Stacking_{base_short}",
                f"SimpleBlend_{base_short}",
                f"{'DLinear' if base_short == 'dlinear' else 'PatchTST'}_multi_local",
            ]
            for metric_tag, loss_fn in (("MAE", lambda yt, yp: np.abs(yt - yp)), ("RMSE_sq", lambda yt, yp: (yt - yp) ** 2)):
                pvals, tmp = [], []
                la = loss_fn(y_te, drh_ens)
                for cmp in comps:
                    lb = loss_fn(y_te, _ens(cmp))
                    dm = diebold_mariano_hac(la, lb, te_valid, horizon=h)
                    ci = moving_block_bootstrap_ci(la - lb, te_valid, block_len=cfg["conformal"]["bootstrap_block_len"],
                                                   n_reps=cfg["conformal"]["bootstrap_reps"], seed=42)
                    # Per-seed individual DM check (never pooled!)
                    seed_sig = 0
                    for s in seeds:
                        dm_s = diebold_mariano_hac(loss_fn(y_te, model_preds_te[drh_name][s]),
                                                   loss_fn(y_te, model_preds_te[cmp][s]), te_valid, horizon=h)
                        if dm_s["p_value"] < 0.05 and dm_s["mean_diff"] < 0:
                            seed_sig += 1
                    pvals.append(dm["p_value"])
                    tmp.append({
                        "horizon": h, "candidate": drh_name, "baseline": cmp, "metric": metric_tag,
                        **dm, "mbb_diff_mean": ci["mean"], "mbb_ci_low": ci["ci_low"], "mbb_ci_high": ci["ci_high"],
                        "per_seed_better_p05": f"{seed_sig}/{len(seeds)}",
                    })
                for rec, pa in zip(tmp, holm_bonferroni(pvals)):
                    rec["p_holm"] = pa
                    dm_rows.append(rec)

    df_per = pd.DataFrame(per_seed_rows)
    df_per.to_csv(out_dir / "point_per_seed.csv", index=False)
    df_agg = df_per.groupby(["horizon", "model", "info_level"], as_index=False).agg(
        val_mae_mean=("val_mae", "mean"),
        test_mae_mean=("test_mae", "mean"),
        test_mae_std=("test_mae", "std"),
        test_rmse_mean=("test_rmse", "mean"),
        test_rmse_std=("test_rmse", "std"),
        test_smape_mean=("test_smape", "mean"),
        test_r2_mean=("test_r2", "mean"),
        n_valid_test=("n_valid_test", "first"),
    )
    df_agg.to_csv(out_dir / "point_summary.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(out_dir / "point_dm_tests.csv", index=False)
    save_json({"meta": {**env_fingerprint(), "config_sha256": dict_sha256(cfg)}, "elapsed_sec": time.perf_counter() - t_all},
              out_dir / "run_meta.json")
    print(f"\n[05_point] Finished all Beijing primary point experiments in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
