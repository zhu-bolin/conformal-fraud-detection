"""Write small fake fraudTrain.csv / fraudTest.csv with the real column layout,
so the pipeline can be smoke-tested without the Kaggle download.

    python tests/make_fake_data.py fake_data
    python run.py --data-dir fake_data --out-dir fake_results
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CATS = ["grocery_pos", "shopping_net", "misc_net", "gas_transport", "home", "entertainment"]


def make(n, start, end, rng, cards):
    t = pd.to_datetime(rng.integers(start.value, end.value, n))
    fraud = (rng.random(n) < 0.006).astype(int)
    amt = np.where(fraud == 1, rng.gamma(2, 250, n), rng.gamma(2, 35, n)).round(2)
    card = rng.choice(cards, n)
    return pd.DataFrame({
        "trans_date_trans_time": t.strftime("%Y-%m-%d %H:%M:%S"),
        "cc_num": card,
        "category": np.where(fraud == 1, rng.choice(CATS[:3], n), rng.choice(CATS, n)),
        "amt": amt,
        "gender": rng.choice(["M", "F"], n),
        "lat": 40 + rng.random(n), "long": -88 + rng.random(n),
        "city_pop": rng.integers(500, 2_000_000, n),
        "dob": pd.to_datetime("1950-01-01") + pd.to_timedelta(rng.integers(0, 18000, n), unit="D"),
        "merch_lat": 40 + rng.random(n), "merch_long": -88 + rng.random(n),
        "is_fraud": fraud,
    })


def main(out_dir):
    rng = np.random.default_rng(0)
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    cards = rng.integers(10**15, 10**16, 2000)
    make(120_000, pd.Timestamp("2019-01-01"), pd.Timestamp("2020-06-21"), rng, cards).to_csv(out / "fraudTrain.csv")
    make(50_000, pd.Timestamp("2020-06-21"), pd.Timestamp("2020-12-31"), rng, cards).to_csv(out / "fraudTest.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fake_data")
