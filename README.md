# Uncertainty Quantification for Fraud Detection

**Status: in progress (Dec 2026).**

## Question

Fraud models output a score, but a score alone doesn't say how much to trust a
given prediction. Conformal prediction turns a model's scores into *prediction
sets* with a coverage guarantee: the true label lands in the set at least
`1 - alpha` of the time.

The catch is class imbalance. Only about 0.58% of transactions are fraud, so the
standard guarantee, which is an average over all transactions, can hold while
coverage on fraud cases is poor. This project tests:

1. Does **standard** split conformal prediction hide poor coverage on the fraud class?
2. Does **class-conditional** (Mondrian) conformal prediction hold its target
   coverage separately for fraudulent and legitimate transactions?
3. What does that cost, measured as the share of transactions sent to human review?
4. Does the guarantee survive **distribution shift**, when the model and thresholds
   are applied to a later time period?

## Data

Kaggle, "Credit Card Transactions Fraud Detection Dataset" (simulated with Sparkov).
Download `fraudTrain.csv` and `fraudTest.csv` into `data/`. The data isn't
committed to this repo.

## Method

| split | period | used for |
|---|---|---|
| train | before 2020-01-01 | fitting the classifier |
| calibration | 2020-01-01 to start of `fraudTest.csv`, random half | computing conformal thresholds |
| test_same | same period, other half | checking the guarantee where it should hold |
| test_shift | the `fraudTest.csv` period | checking the guarantee under shift |

- **Classifier:** scikit-learn `HistGradientBoostingClassifier` on transaction
  features plus per-card history features. History features use only earlier
  transactions, so nothing leaks from the future.
- **Conformal prediction:** written out in `src/cfd/conformal.py` (score =
  1 − predicted probability of the true label). The standard method is
  cross-checked against MAPIE's `SplitConformalClassifier`.
- **Prediction sets:** `{legit}`, `{fraud}`, `{legit, fraud}` (uncertain, so
  human review), or empty.

## Run

```bash
pip install -r requirements.txt
python run.py --data-dir data --alphas 0.1 0.05 0.01 --n-splits 50
pytest -q
```

Results go to `results/metrics.json` and `results/summary.md`. The calibration /
test_same split is random, so `--n-splits 50` repeats it with 50 seeds (same trained
model) and also reports the mean ± sd of each metric. A full run takes about 2 minutes on CPU.

To check the pipeline without the real data:

```bash
python tests/make_fake_data.py fake_data
python run.py --data-dir fake_data --out-dir fake_results
```

## Results

_To be added after running on the full dataset._

## Plan

- [x] Data loading and time-based splits
- [x] Feature engineering using only each card's earlier transactions
- [x] Standard and class-conditional split conformal prediction, with tests
- [x] Experiment runner, cross-checked against MAPIE
- [ ] Results on the full dataset and a short write-up
- [ ] Plot per-class coverage against target coverage for each method
- [ ] Measure coverage month by month in the shift period
- [ ] Compare the review rate against a plain probability-threshold rule
