"""
Creates a SYNTHETIC credit-card-style dataset with the same columns as the Kaggle file
(Time, V1-V28, Amount, Class) so the project runs without downloading anything.

It is NOT real bank data. For real results, download creditcard.csv from Kaggle
(mlg-ulb/creditcardfraud) and save it as data/creditcard.csv - train.py will use it automatically.
"""
import numpy as np
import pandas as pd


def make_sample(n: int = 60000, fraud_rate: float = 0.005, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(0, 1, size=(n, 28)) * np.linspace(2.0, 0.6, 28)
    shift = {2: -2.2, 3: 2.0, 9: -2.0, 10: 1.8, 11: -2.4, 13: -2.8, 16: -1.8}  # indexes -> V3, V4, V10, V11, V12, V14, V17
    f = y == 1
    for j, s in shift.items():
        X[f, j] += s + rng.normal(0, 0.8, f.sum())
    t = np.sort(rng.uniform(0, 172792, n))
    hour = (t / 3600) % 24
    # fraud is slightly more common at night: thin out some daytime fraud rows
    amount = np.where(f, rng.lognormal(3.6, 1.5, n), rng.lognormal(3.4, 1.3, n)).round(2)
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", t.round(0))
    df["Amount"] = amount
    df["Class"] = y
    return df


if __name__ == "__main__":
    d = make_sample()
    d.to_csv("data/sample_transactions.csv", index=False)
    print(d.shape, "fraud rate:", d["Class"].mean())
