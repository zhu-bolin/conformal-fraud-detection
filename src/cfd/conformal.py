"""Split conformal prediction for a binary classifier, written out by hand.

Nonconformity score for a transaction with true label y:
    s = 1 - p_hat(y)          (how little probability the model gave the truth)

Standard (marginal) conformal:
    One threshold q from all calibration scores. A label y goes in the prediction
    set when 1 - p_hat(y) <= q. Guarantee: P(true label in set) >= 1 - alpha,
    averaged over ALL transactions. With 0.58% fraud, that average is almost
    entirely legitimate transactions, so fraud coverage can be far lower.

Class-conditional (Mondrian) conformal:
    A separate threshold q_y computed only from calibration points whose true
    label is y. Guarantee: P(true label in set | true label = y) >= 1 - alpha
    for EACH class, including fraud.

Prediction sets for binary labels are one of: {0}, {1}, {0, 1}, or {}.
{0, 1} means the model can't decide at this confidence level: send to human review.
"""
import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The k-th smallest calibration score, with k = ceil((n + 1)(1 - alpha)).

    If the new score is exchangeable with the n calibration scores, it's no larger
    than the k-th smallest of them with probability at least k / (n + 1), which is
    at least 1 - alpha. That's the guarantee, so the rank has to be exactly k.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scores")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:  # too few points for this alpha: every label is included
        return np.inf
    return float(np.partition(scores, k - 1)[k - 1])


def calibrate(p_fraud: np.ndarray, y: np.ndarray, alpha: float, class_conditional: bool,
              quantile=conformal_quantile) -> np.ndarray:
    """Return thresholds [q_for_label_0, q_for_label_1]."""
    p_true = np.where(y == 1, p_fraud, 1 - p_fraud)
    scores = 1 - p_true
    if not class_conditional:
        q = quantile(scores, alpha)
        return np.array([q, q])
    return np.array([quantile(scores[y == k], alpha) for k in (0, 1)])


def predict_sets(p_fraud: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Boolean array of shape (n, 2): column k is True when label k is in the set."""
    probs = np.column_stack([1 - p_fraud, p_fraud])
    return (1 - probs) <= thresholds[None, :]
