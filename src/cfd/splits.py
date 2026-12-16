"""Time-based splits.

    train         : transactions before TRAIN_END             (fit the model)
    calibration   : TRAIN_END .. SHIFT_START, random half      (fit the conformal thresholds)
    test_same     : TRAIN_END .. SHIFT_START, other half       (same period as calibration)
    test_shift    : SHIFT_START onward (the fraudTest.csv period)

test_same is exchangeable with calibration, so the coverage guarantee should hold
there. test_shift comes from a later period, so it shows what happens to the
guarantee under distribution shift.
"""
import numpy as np
import pandas as pd

TRAIN_END = pd.Timestamp("2020-01-01")


def make_splits(feats: pd.DataFrame, shift_start: pd.Timestamp, seed: int = 0) -> dict[str, pd.DataFrame]:
    train = feats[feats["time"] < TRAIN_END]
    middle = feats[(feats["time"] >= TRAIN_END) & (feats["time"] < shift_start)]
    shift = feats[feats["time"] >= shift_start]

    rng = np.random.default_rng(seed)
    in_cal = rng.random(len(middle)) < 0.5
    return {
        "train": train,
        "calibration": middle[in_cal],
        "test_same": middle[~in_cal],
        "test_shift": shift,
    }
