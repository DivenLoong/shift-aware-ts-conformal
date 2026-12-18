"""Stage 1/4: Deep EDA & decoupled distribution shift diagnostics for Beijing Air-Quality and ETTh1."""

from __future__ import annotations

import time
from pathlib import Path

from ts_conformal.analysis.eda_stats import run_beijing_eda, run_etth1_eda
from ts_conformal.utils import dict_sha256, env_fingerprint, load_yaml, project_root, save_json


def main() -> None:
    t0 = time.perf_counter()
    root = project_root()
    raw_dir = root / "data" / "raw"
    out_dir = root / "results" / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    b_cfg = load_yaml(root / "configs" / "beijing_air.yaml")
    e_cfg = load_yaml(root / "configs" / "etth1.yaml")

    print("[02_eda] Running Beijing Multi-Site Air-Quality EDA ...", flush=True)
    b_eda = run_beijing_eda(raw_dir, b_cfg)
    b_payload = {
        "meta": {**env_fingerprint(), "config_sha256": dict_sha256(b_cfg), "elapsed_sec": time.perf_counter() - t0},
        "eda": b_eda,
    }
    save_json(b_payload, out_dir / "beijing_eda.json")

    t1 = time.perf_counter()
    print("[02_eda] Running ETTh1 EDA ...", flush=True)
    e_eda = run_etth1_eda(raw_dir, e_cfg)
    e_payload = {
        "meta": {**env_fingerprint(), "config_sha256": dict_sha256(e_cfg), "elapsed_sec": time.perf_counter() - t1},
        "eda": e_eda,
    }
    save_json(e_payload, out_dir / "etth1_eda.json")

    print(
        f"[02_eda] Done in {time.perf_counter() - t0:.1f}s | "
        f"Beijing PM2.5 missing={b_eda['missingness']['PM2.5']['rate']*100:.2f}%, "
        f"max_gap={b_eda['missingness']['PM2.5']['max_gap']}h, "
        f"Test Wasserstein={b_eda['target_shift']['test']['wasserstein']:.2f}, "
        f"ARCH-LM p={b_eda['heteroscedasticity']['full']['arch_p']:.2e}",
        flush=True,
    )
    print(
        f"[02_eda] ETTh1 OT Test Wasserstein={e_eda['target_shift']['test']['wasserstein']:.2f}, "
        f"STL trend/seasonal/resid={ {k: round(v, 1) for k, v in e_eda['stl_variance_pct'].items()} }",
        flush=True,
    )


if __name__ == "__main__":
    main()
