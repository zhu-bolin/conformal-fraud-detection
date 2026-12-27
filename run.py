"""Run the full experiment.

    python run.py --data-dir data --alphas 0.1 0.05 0.01 --n-splits 50

Writes metrics.json and summary.md to results/corrected. The files directly in
results/ are the original run, from before the quantile was corrected.

The calibration / test_same split is random. With --n-splits N the experiment is
repeated over split seeds seed..seed+N-1 (same trained model) and the summary
also reports the mean and standard deviation of each metric across splits.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent / "src"))
from cfd.conformal import calibrate, predict_sets  # noqa: E402
from cfd.data import load_data  # noqa: E402
from cfd.evaluate import model_metrics, set_metrics  # noqa: E402
from cfd.features import CATEGORICAL, FEATURES, build_features  # noqa: E402
from cfd.splits import make_splits  # noqa: E402

TEST_SETS = ["test_same", "test_shift"]
REPEATED_METRICS = ["coverage_overall", "coverage_legit", "coverage_fraud", "review_rate", "empty_set_rate",
                    "legit_flagged", "fraud_flagged"]


MAPIE_TOLERANCE = 1e-8  # MAPIE also includes scores up to this far above the threshold


def train_model(X, y, seed):
    # With ~0.6% fraud, learning_rate=0.1 and no L2 penalty diverged after 2 rounds
    # (huge Newton steps on small fraud-heavy leaves). These settings were chosen
    # on a Nov-Dec 2019 holdout inside the training period, not on the test sets.
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0,
        categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=seed,
    )
    return model.fit(X, y)


def mapie_check(model, cal, test, alpha, class_conditional):
    """The same prediction sets from MAPIE's split conformal (LAC score).

    MAPIE has no class-conditional option for this, so that method is checked by
    running MAPIE once per class on that class's calibration rows and keeping only
    that class's column.
    """
    try:
        from mapie.classification import SplitConformalClassifier
    except ImportError:
        return None
    import warnings

    def sets_from(rows):
        mapie = SplitConformalClassifier(estimator=model, confidence_level=1 - alpha,
                                         conformity_score="lac", prefit=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # MAPIE passes arrays without column names
            mapie.conformalize(rows[FEATURES], rows["is_fraud"])
            return mapie.predict_set(test[FEATURES])[1][:, :, 0]

    if not class_conditional:
        return sets_from(cal)
    return np.column_stack([sets_from(cal[cal["is_fraud"] == k])[:, k] for k in (0, 1)])


def conformal_rows(p, y, alphas, model=None, splits=None):
    """One row per (alpha, method). Runs the MAPIE cross-check when model and splits are given."""
    rows = []
    for alpha in alphas:
        for method, cc in [("standard", False), ("class_conditional", True)]:
            q = calibrate(p["calibration"], y["calibration"], alpha, class_conditional=cc)
            row = {"alpha": alpha, "target_coverage": 1 - alpha, "method": method,
                   "threshold_legit": float(q[0]), "threshold_fraud": float(q[1])}
            for k in TEST_SETS:
                sets = predict_sets(p[k], q)
                row[k] = set_metrics(sets, y[k])
                if model is not None:
                    m = mapie_check(model, splits["calibration"], splits[k], alpha, cc)
                    if m is not None:
                        ours = predict_sets(p[k], q + MAPIE_TOLERANCE)
                        row[k]["mapie_agreement"] = float((m == ours).all(axis=1).mean())
            rows.append(row)
    return rows


def summarize_runs(runs):
    """Mean and sd of each metric across repeated splits. runs[i][j] is row j of split i."""
    out = []
    for j, row in enumerate(runs[0]):
        s = {"alpha": row["alpha"], "target_coverage": row["target_coverage"],
             "method": row["method"], "n_splits": len(runs)}
        for k in TEST_SETS:
            s[k] = {}
            for metric in REPEATED_METRICS:
                vals = np.array([run[j][k][metric] for run in runs])
                s[k][metric] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results/corrected")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.05, 0.01])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-splits", type=int, default=1,
                    help="repeat the random calibration/test_same split this many times")
    args = ap.parse_args()

    t0 = time.time()
    train_raw, test_raw = load_data(args.data_dir)
    shift_start = test_raw["trans_date_trans_time"].min()
    feats = build_features(pd.concat([train_raw, test_raw], ignore_index=True))
    splits = make_splits(feats, shift_start, seed=args.seed)
    for name, part in splits.items():
        print(f"{name:12s} {len(part):>9,} rows  fraud rate {part['is_fraud'].mean():.3%}")

    tr = splits["train"]
    model = train_model(tr[FEATURES], tr["is_fraud"], args.seed)

    # Score every post-training transaction once. feats has a 0..n-1 index, so a
    # split's index picks out its rows of these arrays.
    rest = feats.drop(index=tr.index)
    p_all = np.full(len(feats), np.nan)
    p_all[rest.index] = model.predict_proba(rest[FEATURES])[:, 1]
    y_all = feats["is_fraud"].to_numpy()

    def scores(sp):
        return ({k: p_all[v.index] for k, v in sp.items() if k != "train"},
                {k: y_all[v.index] for k, v in sp.items() if k != "train"})

    p, y = scores(splits)
    results = {
        "split_seed": args.seed,
        "model": {k: model_metrics(p[k], y[k]) for k in TEST_SETS},
        "conformal": conformal_rows(p, y, args.alphas, model, splits),
    }
    if args.n_splits > 1:
        runs = [results["conformal"]]
        for s in range(args.seed + 1, args.seed + args.n_splits):
            runs.append(conformal_rows(*scores(make_splits(feats, shift_start, seed=s)), args.alphas))
        results["repeated"] = summarize_runs(runs)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    (out / "summary.md").write_text(summary_table(results), encoding="utf-8")
    print(summary_table(results))
    print(f"done in {time.time() - t0:.0f}s")


def _mean_sd(m, pct=False):
    if pct:
        return f"{m['mean']:.2%} ± {m['sd']:.2%}"
    return f"{m['mean']:.3f} ± {m['sd']:.3f}"


def summary_table(results):
    lines = ["## Classifier", "", "| test set | AUC-PR | AUC-ROC |", "|---|---|---|"]
    for k, m in results["model"].items():
        lines.append(f"| {k} | {m['auc_pr']:.4f} | {m['auc_roc']:.4f} |")
    lines += ["", f"## Conformal prediction (split seed {results['split_seed']})", "",
              "| target | method | test set | coverage (all) | coverage (legit) | coverage (fraud) | review rate | empty sets | fraud caught or reviewed |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in results["conformal"]:
        for k in TEST_SETS:
            m = r[k]
            lines.append(f"| {r['target_coverage']:.0%} | {r['method']} | {k} | {m['coverage_overall']:.3f} | "
                         f"{m['coverage_legit']:.3f} | {m['coverage_fraud']:.3f} | {m['review_rate']:.3%} | {m['empty_set_rate']:.3%} | "
                         f"{m['fraud_caught_or_reviewed']:.3f} |")
    if "repeated" in results:
        n = results["repeated"][0]["n_splits"]
        lines += ["", f"## Conformal prediction, mean ± sd over {n} random calibration / test_same splits", "",
                  "| target | method | test set | coverage (all) | coverage (legit) | coverage (fraud) | review rate | empty sets | fraud flagged | legit flagged |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in results["repeated"]:
            for k in TEST_SETS:
                m = r[k]
                lines.append(f"| {r['target_coverage']:.0%} | {r['method']} | {k} | {_mean_sd(m['coverage_overall'])} | "
                             f"{_mean_sd(m['coverage_legit'])} | {_mean_sd(m['coverage_fraud'])} | "
                             f"{_mean_sd(m['review_rate'], pct=True)} | {_mean_sd(m['empty_set_rate'], pct=True)} | "
                             f"{_mean_sd(m['fraud_flagged'])} | {_mean_sd(m['legit_flagged'], pct=True)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
