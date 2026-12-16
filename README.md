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

## Splits

| split | period | used for |
|---|---|---|
| train | before 2020-01-01 | fitting the classifier |
| calibration | 2020-01-01 to start of `fraudTest.csv`, random half | computing conformal thresholds |
| test_same | same period, other half | checking the guarantee where it should hold |
| test_shift | the `fraudTest.csv` period | checking the guarantee under shift |

## Plan

- [x] Data loading and time-based splits
- [ ] Feature engineering using only each card's earlier transactions
- [ ] Standard and class-conditional split conformal prediction, with tests
- [ ] Experiment runner, cross-checked against MAPIE
- [ ] Results on the full dataset and a short write-up
