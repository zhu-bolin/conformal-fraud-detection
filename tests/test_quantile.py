"""The conformal threshold has to be one exact order statistic: the k-th smallest
calibration score, k = ceil((n + 1)(1 - alpha)). These tests check it against the
definition, against theory, and against MAPIE."""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import run  # noqa: E402
from cfd.conformal import calibrate, conformal_quantile, predict_sets  # noqa: E402
from cfd.features import FEATURES  # noqa: E402

TARGETS = [0.1, 0.05, 0.01]  # 90%, 95% and 99%


def by_definition(scores, alpha):
    """Written straight from the formula, with exact fractions instead of floats."""
    rank = (len(scores) + 1) * (1 - Fraction(str(alpha)))
    k = -(-rank.numerator // rank.denominator)  # round up
    return sorted(scores)[k - 1] if k <= len(scores) else np.inf


@pytest.mark.parametrize("alpha", TARGETS)
def test_matches_the_definition_for_every_size_up_to_500(alpha):
    rng = np.random.default_rng(0)
    for n in range(1, 501):
        scores = rng.random(n)
        assert conformal_quantile(scores, alpha) == by_definition(scores, alpha), n


@pytest.mark.parametrize("alpha, smallest", [(0.1, 9), (0.05, 19), (0.01, 99)])
def test_smallest_calibration_set_that_gives_a_threshold(alpha, smallest):
    """With that many scores the threshold is the largest one. With one fewer, no score is
    high enough for the guarantee, so every label has to be included."""
    scores = np.random.default_rng(1).random(smallest)
    assert conformal_quantile(scores, alpha) == scores.max()
    assert conformal_quantile(scores[:-1], alpha) == np.inf


@pytest.mark.parametrize("alpha", TARGETS)
def test_repeated_scores(alpha):
    rng = np.random.default_rng(2)
    for n in (20, 99, 100, 101, 250):
        scores = rng.choice([0.1, 0.2, 0.7], n, p=[0.6, 0.3, 0.1])
        assert conformal_quantile(scores, alpha) == by_definition(scores, alpha)
    assert conformal_quantile(np.full(200, 0.3), alpha) == 0.3


def test_a_score_equal_to_the_threshold_is_included():
    """Label 1 has score 1 - p. At p = 0.75 it's exactly 0.25."""
    sets = predict_sets(np.array([0.75, 0.7499]), np.array([0.0, 0.25]))
    assert sets[:, 1].tolist() == [True, False]


@pytest.mark.parametrize("alpha", TARGETS)
@pytest.mark.parametrize("n", [100, 149])
def test_average_coverage_is_what_theory_says(alpha, n):
    """For scores spread evenly over 0 to 1, the threshold is its own coverage, and it
    averages k / (n + 1). One rank too high would add 1 / (n + 1)."""
    rng = np.random.default_rng(3)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    average = np.mean([conformal_quantile(rng.random(n), alpha) for _ in range(20_000)])
    assert average == pytest.approx(k / (n + 1), abs=0.2 / (n + 1))


@pytest.mark.parametrize("alpha", TARGETS)
def test_each_method_uses_the_right_scores(alpha):
    rng = np.random.default_rng(4)
    y = (rng.random(5000) < 0.1).astype(int)
    p = np.clip(rng.normal(0.2 + 0.5 * y, 0.2), 0.001, 0.999)
    scores = 1 - np.where(y == 1, p, 1 - p)
    both = by_definition(scores, alpha)
    assert calibrate(p, y, alpha, class_conditional=False).tolist() == [both, both]
    assert calibrate(p, y, alpha, class_conditional=True).tolist() == [
        by_definition(scores[y == 0], alpha), by_definition(scores[y == 1], alpha)]


def test_small_fraud_sample_still_keeps_the_guarantee():
    """60 fraud cases, 95% target, many repeats: fraud coverage averages 58/61 = 95.1%."""
    rng = np.random.default_rng(5)
    covered = []
    for _ in range(4000):
        cal, new = rng.normal(2, 1, 60), rng.normal(2, 1, 20)
        p = 1 / (1 + np.exp(-np.concatenate([cal, rng.normal(-3, 1, 300)])))
        q = calibrate(p, np.repeat([1, 0], [60, 300]), 0.05, class_conditional=True)
        covered.append(predict_sets(1 / (1 + np.exp(-new)), q)[:, 1].mean())
    assert np.mean(covered) == pytest.approx(58 / 61, abs=0.004)


@pytest.fixture(scope="module")
def small_experiment():
    """A model and splits shaped like the real ones, small enough to run in a test."""
    rng = np.random.default_rng(6)
    n = 12_000
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df["is_fraud"] = (rng.random(n) < 1 / (1 + np.exp(3.2 - 2.5 * df["amt"]))).astype(int)
    parts = {"train": df[:4000], "calibration": df[4000:8000], "test_same": df[8000:10_000], "test_shift": df[10_000:]}
    model = HistGradientBoostingClassifier(max_iter=40, random_state=0).fit(
        parts["train"][FEATURES], parts["train"]["is_fraud"])
    held_out = {k: v for k, v in parts.items() if k != "train"}
    p = {k: model.predict_proba(v[FEATURES])[:, 1] for k, v in held_out.items()}
    y = {k: v["is_fraud"].to_numpy() for k, v in held_out.items()}
    return p, y, model, parts


def test_both_methods_give_the_same_sets_as_mapie(small_experiment):
    pytest.importorskip("mapie")
    p, y, model, parts = small_experiment
    rows = run.conformal_rows(p, y, TARGETS, model, parts)
    assert len(rows) == 6
    for row in rows:
        for k in run.TEST_SETS:
            assert row[k]["mapie_agreement"] == 1.0, (row["target_coverage"], row["method"], k)


def test_answers_reviews_and_empty_sets_add_up(small_experiment):
    """Every fraud is flagged, sent to review, called legitimate, or left without an answer."""
    p, y, *_ = small_experiment
    for row in run.conformal_rows(p, y, TARGETS):
        m = row["test_same"]
        sets = predict_sets(p["test_same"], np.array([row["threshold_legit"], row["threshold_fraud"]]))
        fraud = sets[y["test_same"] == 1]
        assert m["fraud_flagged"] == pytest.approx((fraud[:, 1] & ~fraud[:, 0]).mean())
        assert m["fraud_flagged"] <= m["fraud_caught_or_reviewed"] == pytest.approx(m["coverage_fraud"])
