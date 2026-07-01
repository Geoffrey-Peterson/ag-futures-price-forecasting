import os
import numpy as np
import pandas as pd

# ======================================================
# Configuration
# ======================================================

os.makedirs("data/raw", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

# ======================================================
# Helper Functions
# ======================================================

def prepare_price_series(filepath, feature_name):
    """
    Convert price series to lagged daily log returns.
    """

    df = pd.read_csv(filepath)

    df["Date"] = pd.to_datetime(df["Date"])

    df["Close"] = pd.to_numeric(
        df["Close"],
        errors="coerce"
    )

    df[feature_name] = np.log(
        df["Close"] /
        df["Close"].shift(1)
    )

    df[feature_name] = (
        df[feature_name]
        .shift(1)
    )

    return df[
        [
            "Date",
            feature_name
        ]
    ]


def prepare_rate_series(filepath, feature_name):
    """
    Convert interest-rate series to
    lagged first differences.
    """

    df = pd.read_csv(filepath)

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    df["Value"] = pd.to_numeric(
        df["Value"],
        errors="coerce"
    )

    df[feature_name] = (
        df["Value"]
        .diff()
        .shift(1)
    )

    return df[
        [
            "Date",
            feature_name
        ]
    ]

# ======================================================
# Load Financial Variables
# ======================================================

dollar = prepare_price_series(
    "data/raw/dollar_index.csv",
    "dollar_index_return_lag1"
)

oil = prepare_price_series(
    "data/raw/crude_oil.csv",
    "crude_oil_return_lag1"
)

gold = prepare_price_series(
    "data/raw/gold.csv",
    "gold_return_lag1"
)

vix = prepare_price_series(
    "data/raw/vix.csv",
    "vix_return_lag1"
)

sp500 = prepare_price_series(
    "data/raw/sp500.csv",
    "sp500_return_lag1"
)

natural_gas = prepare_price_series(
    "data/raw/natural_gas.csv",
    "natural_gas_return_lag1"
)

treasury10 = prepare_rate_series(
    "data/raw/treasury10y.csv",
    "treasury10y_change_lag1"
)

# ======================================================
# Variables to Merge
# ======================================================

macro_series = [

    dollar,

    oil,

    gold,

    treasury10,

    vix,

    sp500,

    natural_gas,

   

]

# ======================================================
# Merge with Commodity Features
# ======================================================

for commodity in commodities:

    print(f"\nProcessing {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_features.csv"
    )

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    for macro in macro_series:

        df = df.merge(
            macro,
            on="Date",
            how="left"
        )

    df = df.dropna()

    output = (
        f"data/raw/{commodity}_macro.csv"
    )

    df.to_csv(
        output,
        index=False
    )

    print(f"Saved {output}")

print("\nFinished merging macroeconomic variables.")