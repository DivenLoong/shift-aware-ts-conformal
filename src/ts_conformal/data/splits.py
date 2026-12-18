"""All boundaries are exclusive on the right, including supervision targets."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FourWaySplit:
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    calib_start: int
    calib_end: int
    test_start: int
    test_end: int


def make_beijing_splits(timestamps: pd.DatetimeIndex, cfg: dict) -> FourWaySplit:
    bounds = cfg["splits"]
    return FourWaySplit(**{
        key: int(timestamps.get_loc(pd.Timestamp(value))) + int(key.endswith("_end"))
        for key, value in bounds.items()
    })


def make_etth1_splits(cfg: dict, protocol: str) -> FourWaySplit:
    key = {"E1": "protocol_e1_official", "E2": "protocol_e2_conformal"}[protocol.upper()]
    spec = cfg[key]
    # Official E1 uses the entire validation period for model selection.
    calib = spec["calib_slice"] if key == "protocol_e2_conformal" else [spec["test_slice"][0]] * 2
    return FourWaySplit(*spec["train_slice"], *spec["val_slice"], *calib, *spec["test_slice"])


def supervised_origin_indices(
    seg_start: int, seg_end: int, horizon: int, min_history: int
) -> np.ndarray:
    if horizon < 1 or min_history < 0:
        raise ValueError("Require a positive horizon and nonnegative history")
    return np.arange(max(seg_start, min_history), seg_end - horizon, dtype=np.int64)


def make_expanding_oof_folds(
    train_end: int, horizon: int, min_history: int, n_folds: int = 3,
    min_train_frac: float = 0.45, inner_val_frac: float = 0.15,
) -> list[dict]:
    if n_folds < 1 or not (0 < min_train_frac < 1 and 0 < inner_val_frac < 1):
        raise ValueError("Invalid OOF fold count or fractions")
    edges = np.linspace(int(train_end * min_train_frac), train_end, n_folds + 1, dtype=int)
    folds = []
    for start, end in zip(edges[:-1].tolist(), edges[1:].tolist()):
        fit_end = int(start * (1 - inner_val_frac))
        for left, right in ((0, fit_end), (fit_end, start), (start, end)):
            if not supervised_origin_indices(left, right, horizon, min_history).size:
                raise ValueError("OOF stage too short for lookback and horizon")
        folds.append(dict(inner_train_end=fit_end, inner_val_end=start,
                          oof_start=start, oof_end=end))
    return folds
