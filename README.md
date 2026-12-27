# Uncertainty Quantification for Fraud Detection

A 95% guarantee can hold across all card transactions and still miss most of the
fraud. In this test on simulated data, the standard method covered 95.0% of
transactions but only 13.9% of the fraud. Giving fraud its own threshold raised that
to 95.0%.

## Question

Fraud models output a score, but a score alone doesn't say how much to trust a
given prediction. Conformal prediction turns a model's scores into *prediction
sets* with a coverage guarantee: the true label lands in the set at least
`1 - alpha` of the time.

The catch is class imbalance. Only 0.52% of these transactions are fraud, so the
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
`fraudTest.csv` has 555,719 (0.39% fraud). All results come from the files with these
SHA-256 checksums:

```
fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d  fraudTrain.csv
12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0  fraudTest.csv
```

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
  1 − predicted probability of the true label). The threshold is the k-th smallest
  calibration score, with k = ⌈(n + 1)(1 − alpha)⌉. Both methods are checked against
  MAPIE's `SplitConformalClassifier`, the class-conditional one by running MAPIE once
  per class. The thresholds are identical, and so is every prediction set on both test
  sets. (MAPIE also includes scores up to 1e-8 above the threshold, and the check allows
  for that.)
- **Prediction sets:** each transaction gets one of these.

| set | what it means here | does it cover the true label? |
|---|---|---|
| `{legit}` or `{fraud}` | one answer | only when it's right |
| `{legit, fraud}` | can't tell, so a person should look | always |
| empty | neither label fits at this threshold | never |

## Run

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
python run.py --data-dir data --alphas 0.1 0.05 0.01 --n-splits 50
pytest -q
```

Results go to `metrics.json` and `summary.md` in `results/corrected/`. The files directly
in `results/` are the original run and stay as they are. The calibration / test_same split
is random, so `--n-splits 50` repeats it with 50 seeds (same trained model) and also
reports the mean ± sd of each metric. A full run takes about 2 minutes on CPU.

`requirements.txt` has minimum versions. `requirements-lock.txt` has exact ones, for Python 3.13.

To check the pipeline without the real data:

```bash
python tests/make_fake_data.py fake_data
python run.py --data-dir fake_data --out-dir fake_results
```

## Results

**These numbers are from the corrected run, measured on the full dataset.** The original
run, from before the correction described below, is in `results/metrics.json`.

Classifier: AUC-PR 0.919 on test_same (Jan–Jun 2020) and 0.875 on test_shift
(Jun–Dec 2020); AUC-ROC 0.998 and 0.997. The conformal results below are the
mean ± sd over 50 random calibration / test_same splits with the same trained
model (full output in `results/corrected/`). Coverage is the share of transactions whose
true label is in the prediction set. *Flagged* means the set is `{fraud}` alone.

| target | method | test set | coverage (all) | coverage (legit) | coverage (fraud) | review rate | empty sets | fraud flagged | legit flagged |
|---|---|---|---|---|---|---|---|---|---|
| 90% | standard | test_same | 0.900 ± 0.001 | 0.905 ± 0.001 | 0.039 ± 0.004 | 0.00% ± 0.00% | 10.00% ± 0.10% | 0.039 ± 0.004 | 0.00% ± 0.00% |
| 90% | standard | test_shift | 0.893 ± 0.001 | 0.897 ± 0.001 | 0.027 ± 0.001 | 0.00% ± 0.00% | 10.66% ± 0.06% | 0.027 ± 0.001 | 0.00% ± 0.00% |
| 90% | class_conditional | test_same | 0.900 ± 0.001 | 0.900 ± 0.001 | 0.901 ± 0.011 | 0.00% ± 0.00% | 9.83% ± 0.11% | 0.901 ± 0.011 | 0.18% ± 0.02% |
| 90% | class_conditional | test_shift | 0.891 ± 0.001 | 0.891 ± 0.001 | 0.873 ± 0.004 | 0.00% ± 0.00% | 10.75% ± 0.06% | 0.873 ± 0.004 | 0.20% ± 0.02% |
| 95% | standard | test_same | 0.950 ± 0.001 | 0.955 ± 0.001 | 0.139 ± 0.008 | 0.00% ± 0.00% | 5.00% ± 0.05% | 0.139 ± 0.008 | 0.00% ± 0.00% |
| 95% | standard | test_shift | 0.949 ± 0.000 | 0.952 ± 0.000 | 0.100 ± 0.000 | 0.00% ± 0.00% | 5.13% ± 0.03% | 0.100 ± 0.000 | 0.00% ± 0.00% |
| 95% | class_conditional | test_same | 0.950 ± 0.001 | 0.950 ± 0.001 | 0.950 ± 0.011 | 0.00% ± 0.00% | 4.41% ± 0.13% | 0.950 ± 0.011 | 0.60% ± 0.11% |
| 95% | class_conditional | test_shift | 0.946 ± 0.000 | 0.946 ± 0.000 | 0.931 ± 0.009 | 0.00% ± 0.00% | 4.71% ± 0.13% | 0.931 ± 0.009 | 0.66% ± 0.12% |
| 99% | standard | test_same | 0.990 ± 0.000 | 0.993 ± 0.000 | 0.425 ± 0.011 | 0.00% ± 0.00% | 0.97% ± 0.03% | 0.425 ± 0.011 | 0.00% ± 0.00% |
| 99% | standard | test_shift | 0.990 ± 0.000 | 0.993 ± 0.000 | 0.366 ± 0.003 | 0.00% ± 0.00% | 0.93% ± 0.02% | 0.366 ± 0.003 | 0.00% ± 0.00% |
| 99% | class_conditional | test_same | 0.990 ± 0.000 | 0.990 ± 0.000 | 0.991 ± 0.004 | 3.78% ± 0.98% | 0.00% ± 0.00% | 0.969 ± 0.004 | 1.01% ± 0.03% |
| 99% | class_conditional | test_shift | 0.989 ± 0.000 | 0.989 ± 0.000 | 0.986 ± 0.004 | 4.02% ± 1.06% | 0.00% ± 0.00% | 0.953 ± 0.001 | 1.12% ± 0.02% |

- **Standard conformal hides poor fraud coverage.** It meets its overall target at
  every level but covers only 3.9%, 13.9% and 42.5% of fraud at the 90%, 95% and
  99% targets. Its threshold is set almost entirely by legitimate transactions,
  which make up 99.4% of the calibration data.
- **Class-conditional conformal fixes this.** Fraud coverage matches the target on
  test_same (0.901, 0.950, 0.991).
- **At 90% and 95%, most of the misses are empty sets.** An empty set can't contain
  the true label, so it always counts as a miss. It never helps reach the target.
  The classifier separates the two classes well, so a 90% target sets a very strict
  threshold, and the least certain 10% of transactions match neither label. Empty
  sets are 88% to 100% of the misses at these two targets.
- **At 99% every transaction gets an answer, at a cost.** With class-conditional
  thresholds there are no empty sets, but 3.8% ± 1.0% of transactions go to human
  review. That share moves a lot between calibration splits: it was 1.4% in the
  first one. Every miss is now a wrong single label, so about 1% of legitimate
  transactions come out as `{fraud}`. Fraud is so rare that these outnumber the real
  cases. In the first split, 1,848 of the 2,920 `{fraud}` answers on test_same were
  legitimate, and 6,174 of 8,218 on test_shift.
- **Under distribution shift the guarantee weakens slightly.** It assumes the new
  data looks like the calibration data. In the later period,
  class-conditional fraud coverage falls 2.7, 1.9 and 0.4 points short of the three
  targets (0.873, 0.931, 0.986). Over the same period the fraud rate drops
  from 0.60% to 0.39% and the classifier gets worse (AUC-PR 0.919 → 0.875).
- **Of these three targets, only 99% with a separate fraud threshold is practical
  here.** It's the one setting that never leaves a transaction without an answer.
  That holds for this classifier on this simulated data, and only if someone can
  review about 4% of transactions and check the `{fraud}` answers before anything
  is blocked.

## Correction (December 2026)

The original run used a threshold one rank too high: the (k + 1)-th smallest calibration
score instead of the k-th. `np.quantile` with `method="higher"` rounded up a second time.
The guarantee still held, because a higher threshold only makes the sets larger. But they
were larger than they needed to be.

**What theory predicts.** On average the extra rank adds 1 / (n + 1) to the coverage, so
only the fraud threshold should move enough to matter:

| method | calibration scores behind the threshold | extra coverage |
|---|---:|---:|
| standard | about 185,000 | 0.0005 points |
| class_conditional, legit | about 184,000 | 0.0005 points |
| class_conditional, fraud | about 1,100 | 0.09 points |

**What was measured.** Both thresholds, applied to the same trained model and the same 50
splits of the full dataset:

| class_conditional | original | corrected |
|---|---:|---:|
| fraud coverage at 90%, test_same | 90.25% | 90.15% |
| fraud coverage at 95%, test_same | 95.13% | 95.05% |
| fraud coverage at 99%, test_same | 99.11% | 99.05% |
| fraud coverage at 90%, test_shift | 87.38% | 87.31% |
| fraud coverage at 95%, test_shift | 93.22% | 93.11% |
| fraud coverage at 99%, test_shift | 98.77% | 98.64% |
| sent to review at 99%, test_same | 4.14% | 3.78% |
| sent to review at 99%, test_shift | 4.40% | 4.02% |
| fraud flagged at 99%, test_same | 96.86% | 96.86% |

The standard method never moves by more than 0.02 points. The full comparison is in
`results/corrected/quantile_effect.md`, and this repeats it:

```bash
python scripts/compare_quantiles.py --data-dir data --n-splits 50
```

The original numbers can be reproduced too. At commit `7e400cb`, `run.py` with the options
above writes the same `results/metrics.json`, value for value, with the versions in
`requirements-lock.txt`.

`tests/test_quantile.py` checks the threshold against the definition for every calibration
size up to 500, with repeated scores, at the smallest sizes that work, and against MAPIE.

## Limits

- **Coverage isn't detection.** Coverage asks whether the true label is in the set. A
  `{legit, fraud}` set covers a fraud without catching it, and coverage says nothing
  about false alarms. That's why the table has flagged fraud and flagged legitimate
  transactions in their own columns.
- **The data is simulated.** Real fraud changes and hides, so real coverage and
  review rates would differ.
- **There are few fraud cases.** The first test_same split has 1,115, and the
  calibration half is about the same size. That's why the fraud threshold, and the
  review rate with it, moves between splits.
- **The ± covers one source of variation.** It comes from 50 random calibration /
  test_same splits with one trained model. test_shift is the same data every time, so
  there it only shows the effect of the calibration split.
