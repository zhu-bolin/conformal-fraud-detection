"""What correcting the conformal quantile changes, with the same model and the same splits.

    python scripts/compare_quantiles.py --data-dir data --n-splits 50

The first version of src/cfd/conformal.py returned the calibration score one rank
above the right one. This applies both to every split and writes the averages and
the differences to results/corrected/quantile_effect.json and .md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from cfd.conformal import calibrate, conformal_quantile, predict_sets  # noqa: E402
from cfd.data import load_data  # noqa: E402
from cfd.evaluate import set_metrics  # noqa: E402
from cfd.features import FEATURES, build_features  # noqa: E402
from cfd.splits import make_splits  # noqa: E402
from run import TEST_SETS, train_model  # noqa: E402

METRICS = ["coverage_overall", "coverage_legit", "coverage_fraud", "review_rate", "empty_set_rate",
           "legit_flagged", "fraud_flagged"]


def one_rank_high(scores, alpha):
    """The quantile as it was before the correction."""
    level = np.ceil((len(scores) + 1) * (1 - alpha)) / len(scores)
    return np.inf if level > 1 else float(np.quantile(scores, level, method="higher"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results/corrected")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.05, 0.01])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-splits", type=int, default=50)
    args = ap.parse_args()

    train_raw, test_raw = load_data(args.data_dir)
    shift_start = test_raw["trans_date_trans_time"].min()
    feats = build_features(pd.concat([train_raw, test_raw], ignore_index=True))
    train = make_splits(feats, shift_start, seed=args.seed)["train"]
    model = train_model(train[FEATURES], train["is_fraud"], args.seed)
    rest = feats.drop(index=train.index)
    p = np.full(len(feats), np.nan)
    p[rest.index] = model.predict_proba(rest[FEATURES])[:, 1]
    y = feats["is_fraud"].to_numpy()

    rows = []
    for seed in range(args.seed, args.seed + args.n_splits):
        splits = {k: v.index for k, v in make_splits(feats, shift_start, seed=seed).items()}
        cal = splits["calibration"]
        for alpha in args.alphas:
            for cc in (False, True):
                for name, quantile in (("before", one_rank_high), ("after", conformal_quantile)):
                    q = calibrate(p[cal], y[cal], alpha, cc, quantile)
                    for k in TEST_SETS:
                        m = set_metrics(predict_sets(p[splits[k]], q), y[splits[k]])
                        rows.append({"split": seed, "target": 1 - alpha,
                                     "method": "class_conditional" if cc else "standard",
                                     "test_set": k, "quantile": name, **{c: m[c] for c in METRICS}})

    df = pd.DataFrame(rows)
    keys = ["target", "method", "test_set"]
    wide = df.pivot(index=keys + ["split"], columns="quantile", values=METRICS)
    out, lines = [], ["| target | method | test set | " + " | ".join(METRICS) + " |", "|---" * (3 + len(METRICS)) + "|"]
    for key, g in wide.groupby(level=keys, sort=False):
        row = dict(zip(keys, key)) | {"n_splits": len(g)}
        for c in METRICS:
            change = g[c]["after"] - g[c]["before"]
            row[c] = {"before": float(g[c]["before"].mean()), "after": float(g[c]["after"].mean()),
                      "after_sd": float(g[c]["after"].std(ddof=1)), "mean_change": float(change.mean()),
                      "largest_change": float(change.loc[change.abs().idxmax()])}
        out.append(row)
        lines.append(f"| {key[0]:.0%} | {key[1]} | {key[2]} | "
                     + " | ".join(f"{row[c]['before']:.3%} → {row[c]['after']:.3%}" for c in METRICS) + " |")

    folder = Path(args.out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "quantile_effect.json").write_text(json.dumps(out, indent=2) + "\n")
    (folder / "quantile_effect.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
