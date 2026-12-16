import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cfd.conformal import calibrate, conformal_quantile, predict_sets  # noqa: E402
from cfd.evaluate import set_metrics  # noqa: E402


def _imbalanced(n, fraud_rate, rng):
    """Fake scores from a decent but imperfect model on rare-positive data."""
    y = (rng.random(n) < fraud_rate).astype(int)
    logit = rng.normal(-4, 1.5, n) + y * rng.normal(4, 2, n)
    return 1 / (1 + np.exp(-logit)), y


def test_quantile_too_few_points_includes_everything():
    assert conformal_quantile(np.array([0.1, 0.2]), alpha=0.01) == np.inf


def test_class_conditional_covers_each_class():
    rng = np.random.default_rng(0)
    alpha = 0.1
    fraud_cov = []
    for _ in range(20):
        p_cal, y_cal = _imbalanced(40_000, 0.01, rng)
        p_test, y_test = _imbalanced(40_000, 0.01, rng)
        q = calibrate(p_cal, y_cal, alpha, class_conditional=True)
        m = set_metrics(predict_sets(p_test, q), y_test)
        assert m["coverage_legit"] > 1 - alpha - 0.01
        fraud_cov.append(m["coverage_fraud"])
    # the guarantee is on average over calibration draws
    assert np.mean(fraud_cov) >= 1 - alpha - 0.01


def test_standard_holds_overall_but_can_miss_fraud():
    rng = np.random.default_rng(1)
    p_cal, y_cal = _imbalanced(100_000, 0.005, rng)
    p_test, y_test = _imbalanced(100_000, 0.005, rng)
    q = calibrate(p_cal, y_cal, 0.1, class_conditional=False)
    m = set_metrics(predict_sets(p_test, q), y_test)
    assert m["coverage_overall"] >= 0.89
    assert m["coverage_fraud"] < m["coverage_legit"]
