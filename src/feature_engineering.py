import os
import numpy as np
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

for commodity in commodities:

    print(f"Processing {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}.csv"
    )

    df["Date"] = pd.to_datetime(df["Date"])

    # Daily log returns
    df["log_return"] = np.log(
        df["Close"] /
        df["Close"].shift(1)
    )

    # Lagged returns
    df["lag1"] = df["log_return"].shift(1)

    df["lag2"] = df["log_return"].shift(2)

    # Rolling volatility
    df["vol10"] = (
        df["log_return"]
        .rolling(10)
        .std()
    )

    df["vol20"] = (
        df["log_return"]
        .rolling(20)
        .std()
    )

    df["vol30"] = (
        df["log_return"]
        .rolling(30)
        .std()
    )

    df["vol60"] = (
        df["log_return"]
        .rolling(60)
        .std()
    )

    df = df.dropna()

    df.to_csv(
        f"data/raw/{commodity}_features.csv",
        index=False
    )

    print(f"Saved data/raw/{commodity}_features.csv")

print("\nFeature engineering complete.")