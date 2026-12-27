"""Metrics for prediction sets and for the underlying classifier."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def set_metrics(sets: np.ndarray, y: np.ndarray) -> dict:
    """Coverage asks whether the true label is in the set. What happens to the
    transaction is a separate question: flagged, sent to review, or unanswered."""
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)
    fraud = y == 1
    flagged = sets[:, 1] & ~sets[:, 0]                       # the answer is {1}, fraud
    return {
        "n": int(len(y)),
        "n_fraud": int(fraud.sum()),
        "coverage_overall": float(covered.mean()),
        "coverage_legit": float(covered[~fraud].mean()),
        "coverage_fraud": float(covered[fraud].mean()) if fraud.any() else float("nan"),
        "review_rate": float((size == 2).mean()),            # {0,1}: uncertain, human review
        "flagged_fraud_only_rate": float(flagged.mean()),
        "legit_flagged": float(flagged[~fraud].mean()),      # false alarms, as a share of legitimate transactions
        "fraud_flagged": float(flagged[fraud].mean()) if fraud.any() else float("nan"),
        "empty_set_rate": float((size == 0).mean()),
        # share of actual fraud that is either flagged {1} or sent to review {0,1}
        "fraud_caught_or_reviewed": float(sets[fraud, 1].mean()) if fraud.any() else float("nan"),
    }


def model_metrics(p_fraud: np.ndarray, y: np.ndarray) -> dict:
    return {
        "auc_pr": float(average_precision_score(y, p_fraud)),
        "auc_roc": float(roc_auc_score(y, p_fraud)),
    }
