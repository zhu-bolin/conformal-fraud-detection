"""Load the Kaggle "Credit Card Transactions Fraud Detection" data (Sparkov simulation).

Expected files in the data directory:
    fraudTrain.csv  (~1.30M rows, roughly Jan 2019 - Jun 2020)
    fraudTest.csv   (~0.56M rows, roughly Jun 2020 - Dec 2020)
"""
from pathlib import Path

import pandas as pd

USECOLS = [
    "trans_date_trans_time", "cc_num", "category", "amt", "gender",
    "lat", "long", "city_pop", "dob", "merch_lat", "merch_long", "is_fraud",
]


def load_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=USECOLS)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    return df


def load_data(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_file, test_file) as raw DataFrames."""
    data_dir = Path(data_dir)
    train = load_file(data_dir / "fraudTrain.csv")
    test = load_file(data_dir / "fraudTest.csv")
    return train, test
