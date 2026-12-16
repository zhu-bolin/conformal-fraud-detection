"""Feature engineering.

Every per-card feature only uses transactions that happened *before* the current
one, so nothing from the future leaks into a prediction.
"""
import numpy as np
import pandas as pd

FEATURES = [
    "amt", "log_amt", "category", "hour", "day_of_week", "age", "gender_m",
    "log_city_pop", "distance_km", "secs_since_prev", "amt_vs_card_mean",
    "card_txn_count",
]
CATEGORICAL = ["category"]


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features. Call this on all transactions combined, sorted by time,
    so card history carries over from the train file into the test file."""
    df = df.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)
    t = df["trans_date_trans_time"]

    out = pd.DataFrame(index=df.index)
    out["time"] = t
    out["is_fraud"] = df["is_fraud"].astype(int)
    out["amt"] = df["amt"]
    out["log_amt"] = np.log1p(df["amt"])
    out["category"] = df["category"].astype("category").cat.codes
    out["hour"] = t.dt.hour
    out["day_of_week"] = t.dt.dayofweek
    out["age"] = (t - df["dob"]).dt.days / 365.25
    out["gender_m"] = (df["gender"] == "M").astype(int)
    out["log_city_pop"] = np.log1p(df["city_pop"])
    out["distance_km"] = _haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    card = df.groupby("cc_num", sort=False)
    out["secs_since_prev"] = card["trans_date_trans_time"].diff().dt.total_seconds().fillna(-1)
    prior_sum = card["amt"].cumsum() - df["amt"]
    prior_n = card.cumcount()
    prior_mean = (prior_sum / prior_n.replace(0, np.nan)).fillna(df["amt"])
    out["amt_vs_card_mean"] = df["amt"] / prior_mean.clip(lower=1.0)
    out["card_txn_count"] = prior_n
    return out
