# Uncertainty Quantification for Fraud Detection

**Status: first results on the full dataset (Dec 2026).**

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

Across both files there are 1,852,394 transactions, of which 9,651 are fraud
(0.52%). `fraudTrain.csv` has 1,296,675 transactions (0.58% fraud) and
`fraudTest.csv` has 555,719 (0.39% fraud).

The hand-written standard conformal method agrees with MAPIE on at least
99.9995% of transactions in every comparison in `results/metrics.json` (at most
2 transactions differ out of 555,719).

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

Classifier: AUC-PR 0.919 on test_same (Jan–Jun 2020) and 0.875 on test_shift
(Jun–Dec 2020); AUC-ROC 0.998 on both. The conformal results below are the
mean ± sd over 50 random calibration / test_same splits with the same trained
model (`python run.py --n-splits 50`; full output in `results/`). Coverage is the
share of transactions whose true label is in the prediction set.

| target | method | test set | coverage (all) | coverage (legit) | coverage (fraud) | review rate | empty sets |
|---|---|---|---|---|---|---|---|
| 90% | standard | test_same | 0.900 ± 0.001 | 0.905 ± 0.001 | 0.039 ± 0.004 | 0.00% ± 0.00% | 10.00% ± 0.10% |
| 90% | standard | test_shift | 0.893 ± 0.001 | 0.897 ± 0.001 | 0.027 ± 0.001 | 0.00% ± 0.00% | 10.66% ± 0.06% |
| 90% | class_conditional | test_same | 0.900 ± 0.001 | 0.900 ± 0.001 | 0.902 ± 0.012 | 0.00% ± 0.00% | 9.83% ± 0.11% |
| 90% | class_conditional | test_shift | 0.891 ± 0.001 | 0.891 ± 0.001 | 0.874 ± 0.004 | 0.00% ± 0.00% | 10.74% ± 0.06% |
| 95% | standard | test_same | 0.950 ± 0.001 | 0.955 ± 0.001 | 0.139 ± 0.008 | 0.00% ± 0.00% | 5.00% ± 0.05% |
| 95% | standard | test_shift | 0.949 ± 0.000 | 0.952 ± 0.000 | 0.100 ± 0.000 | 0.00% ± 0.00% | 5.13% ± 0.03% |
| 95% | class_conditional | test_same | 0.950 ± 0.001 | 0.950 ± 0.001 | 0.951 ± 0.011 | 0.00% ± 0.00% | 4.40% ± 0.13% |
| 95% | class_conditional | test_shift | 0.946 ± 0.000 | 0.946 ± 0.000 | 0.932 ± 0.009 | 0.00% ± 0.00% | 4.69% ± 0.13% |
| 99% | standard | test_same | 0.990 ± 0.000 | 0.993 ± 0.000 | 0.425 ± 0.011 | 0.00% ± 0.00% | 0.97% ± 0.03% |
| 99% | standard | test_shift | 0.990 ± 0.000 | 0.993 ± 0.000 | 0.366 ± 0.003 | 0.00% ± 0.00% | 0.93% ± 0.02% |
| 99% | class_conditional | test_same | 0.990 ± 0.000 | 0.990 ± 0.000 | 0.991 ± 0.004 | 4.14% ± 1.08% | 0.00% ± 0.00% |
| 99% | class_conditional | test_shift | 0.989 ± 0.000 | 0.989 ± 0.000 | 0.988 ± 0.004 | 4.40% ± 1.17% | 0.00% ± 0.00% |

- **Standard conformal hides poor fraud coverage.** It meets its overall target at
  every level but covers only 3.9%, 13.9% and 42.5% of fraud at the 90%, 95% and
  99% targets. Its threshold is set almost entirely by legitimate transactions,
  which make up 99.4% of the calibration data.
- **Class-conditional conformal fixes this.** Fraud coverage matches the target on
  test_same (0.902, 0.951, 0.991). At the 99% target the cost is sending
  4.1% ± 1.1% of transactions to human review, and that cost varies noticeably
  from one calibration split to another.
- **Under distribution shift the guarantee weakens slightly.** In the later period,
  class-conditional fraud coverage falls 2.6 and 1.8 points short of the 90% and
  95% targets but holds at 99% (0.988). Over the same period the fraud rate drops
  from 0.60% to 0.39% and the classifier gets worse (AUC-PR 0.919 → 0.875).
- **Only the 99% target is practical here.** The classifier is already right on
  more than 99.8% of transactions, so at 90% and 95% both methods reach their
  target partly by giving 5–10% of transactions an empty prediction set (neither
  legit nor fraud), which is not useful in practice.

## Plan

- [x] Data loading and time-based splits
- [x] Feature engineering using only each card's earlier transactions
- [x] Standard and class-conditional split conformal prediction, with tests
- [x] Experiment runner, cross-checked against MAPIE
- [x] Results on the full dataset and a short write-up
- [ ] Plot per-class coverage against target coverage for each method
- [ ] Measure coverage month by month in the shift period
- [ ] Compare the review rate against a plain probability-threshold rule
