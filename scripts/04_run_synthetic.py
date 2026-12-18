"""Stage 4: Controlled Synthetic Distribution Shift Benchmark (4 scenarios x 4 horizons x 3 seeds)."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd

from ts_conformal.conformal.methods import haci_factorial, run_online_conformal
from ts_conformal.data.synthetic import generate_synthetic_scenario
from ts_conformal.eval.metrics import compute_interval_metrics, diebold_mariano_hac, holm_bonferroni
from ts_conformal.utils import env_fingerprint, project_root, save_json

SCENARIOS = ["S1_abrupt_shift", "S2_gradual_drift", "S3_heteroscedastic", "S4_periodic_regime"]
HORIZONS = [1, 6, 12, 24]
SEEDS = [42, 1024, 2026]
ALPHA = 0.10


def main() -> None:
    t0 = time.perf_counter()
    root = project_root()
    out_dir = root / "results" / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    dm_rows = []
    trace_bundle = {}

    for sc in SCENARIOS:
        for h in HORIZONS:
            for seed in SEEDS:
                data = generate_synthetic_scenario(sc, horizon=h, n_total=6000, seed=seed)
                sp = data["splits"]
                sl = slice(sp.calib_start, sp.test_end)
                calib_len = sp.calib_end - sp.calib_start
                y_true = data["y_true"][sl]
                y_pred = data["y_pred"][sl]
                is_valid = data["is_valid"][sl]
                sigma_hat = data["sigma_hat"][sl]
                q_low = data["q_low"][sl]
                q_high = data["q_high"][sl]

                y_test = y_true[calib_len:]
                valid_test = is_valid[calib_len:]
                # Freeze regime thresholds strictly from Train true_sigma (or sigma_hat)
                train_sig = data["true_sigma"][sp.train_start : sp.train_end]
                reg_thr = (float(np.quantile(train_sig, 0.50)), float(np.quantile(train_sig, 0.90)))
                test_sig = data["true_sigma"][sp.test_start : sp.test_end]
                shift_idx = data["shift_indices"][0] if sc == "S1_abrupt_shift" else None

                common = dict(
                    y_true=y_true, y_pred=y_pred, is_valid=is_valid, calib_len=calib_len,
                    horizon=h, alpha=ALPHA, sigma_hat=sigma_hat, q_low=q_low, q_high=q_high,
                    window_size=400, decay_rho=0.992, gamma=0.01,
                    gammas=(0.005, 0.01, 0.02, 0.05), clip_bounds=(0.005, 0.995), eps=0.05,
                    eta=0.1, p=24, refit_every=168,
                )

                method_outputs = {}
                for m in ("quantile_baseline", "scp", "normalized_scp", "cqr", "adaptive_cqr",
                          "weighted_cp", "aci_raw", "aci_clipped", "agaci", "spci"):
                    method_outputs[m] = run_online_conformal(m, **common)

                # Full 2^3 factorial (F000..F111; F111 = H-ACI)
                for a_sw, b_sw, c_sw in itertools.product((False, True), repeat=3):
                    tag = f"F{int(a_sw)}{int(b_sw)}{int(c_sw)}"
                    method_outputs[tag] = haci_factorial(a_sw, b_sw, c_sw, **common)

                for m_name, out in method_outputs.items():
                    met = compute_interval_metrics(
                        y_test, out["lower"], out["upper"], valid_test, ALPHA,
                        rolling_window=100, regime_values=test_sig,
                        regime_thresholds=reg_thr, shift_idx=shift_idx,
                    )
                    rows.append({
                        "scenario": sc,
                        "horizon": h,
                        "seed": seed,
                        "method": m_name,
                        "coverage": met["coverage"],
                        "coverage_error": met["coverage_error"],
                        "mpiw_finite": met["mpiw_finite"],
                        "winkler_finite": met["winkler_finite"],
                        "rolling_cov_mae": met["rolling_cov_mae"],
                        "rolling_cov_max_dev": met["rolling_cov_max_dev"],
                        "cov_low": met["regime_coverage"].get("low", np.nan),
                        "cov_mid": met["regime_coverage"].get("mid", np.nan),
                        "cov_extreme": met["regime_coverage"].get("extreme_top10", np.nan),
                        "recovery_steps": met["recovery_steps"],
                        "max_cov_drop": met["max_cov_drop"],
                        "clip_trigger_rate": out["clip_trigger_rate"],
                        "inf_interval_rate": out["inf_interval_rate"],
                        "empty_interval_rate": out["empty_interval_rate"],
                    })

                # DM-HAC Winkler comparison: H-ACI (F111) vs primary baselines
                from ts_conformal.eval.metrics import winkler_score

                f111 = method_outputs["F111"]
                w_haci = winkler_score(y_test, f111["lower"], f111["upper"], ALPHA)
                comp_names = ["scp", "aci_clipped", "agaci", "adaptive_cqr", "spci"]
                pvals = []
                temp_dm = []
                for base in comp_names:
                    ob = method_outputs[base]
                    w_base = winkler_score(y_test, ob["lower"], ob["upper"], ALPHA)
                    both_fin = valid_test & np.isfinite(w_haci) & np.isfinite(w_base)
                    dm = diebold_mariano_hac(w_haci, w_base, both_fin, horizon=h)
                    pvals.append(dm["p_value"])
                    temp_dm.append({"scenario": sc, "horizon": h, "seed": seed, "baseline": base, **dm})
                padj = holm_bonferroni(pvals)
                for rec, pa in zip(temp_dm, padj):
                    rec["p_holm"] = pa
                    dm_rows.append(rec)

                # Save representative trace for visualization (seed=42, h=1 and h=12)
                if seed == 42 and h in (1, 12) and sc in ("S1_abrupt_shift", "S3_heteroscedastic", "S4_periodic_regime"):
                    trace_bundle[f"{sc}_h{h}"] = {
                        "y_test": y_test.tolist(),
                        "y_pred": y_pred[calib_len:].tolist(),
                        "true_sigma": test_sig.tolist(),
                        "shift_indices": data["shift_indices"],
                        "methods": {
                            k: {"lower": method_outputs[k]["lower"].tolist(),
                                "upper": method_outputs[k]["upper"].tolist(),
                                "alpha_trace": method_outputs[k]["alpha_trace"].tolist()}
                            for k in ("scp", "aci_raw", "agaci", "spci", "F111")
                        },
                    }
            print(f"[04_synthetic] Finished {sc} H={h} (3 seeds)", flush=True)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(out_dir / "synthetic_per_seed.csv", index=False)
    agg = df_res.groupby(["scenario", "horizon", "method"], as_index=False).agg(
        coverage_mean=("coverage", "mean"),
        coverage_std=("coverage", "std"),
        winkler_mean=("winkler_finite", "mean"),
        winkler_std=("winkler_finite", "std"),
        mpiw_mean=("mpiw_finite", "mean"),
        rolling_cov_mae_mean=("rolling_cov_mae", "mean"),
        cov_extreme_mean=("cov_extreme", "mean"),
        recovery_steps_mean=("recovery_steps", "mean"),
        max_cov_drop_mean=("max_cov_drop", "mean"),
        clip_rate_mean=("clip_trigger_rate", "mean"),
        inf_rate_mean=("inf_interval_rate", "mean"),
    )
    agg.to_csv(out_dir / "synthetic_summary.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(out_dir / "synthetic_dm_tests.csv", index=False)
    save_json({"meta": env_fingerprint(), "elapsed_sec": time.perf_counter() - t0, "traces": trace_bundle},
              out_dir / "synthetic_traces.json")
    print(f"[04_synthetic] All done in {time.perf_counter() - t0:.1f}s -> results/synthetic/", flush=True)


if __name__ == "__main__":
    main()
