import os
import pandas as pd
from fredapi import Fred

# ======================================================
# Configuration
# ======================================================

FRED_API_KEY = "61cbccef4e6658daa7ca4c5dc7ffa73c" 

fred = Fred(api_key=FRED_API_KEY)

os.makedirs("data/raw/global", exist_ok=True)

# ======================================================
# IMF Global Commodity Price Index
# ======================================================

SERIES = "PALLFNFINDEXM"

print("Downloading IMF Global Commodity Price Index...")

series = fred.get_series(SERIES)

df = (
    series
    .rename("Close")
    .to_frame()
    .reset_index()
)

df.columns = [
    "Date",
    "Close"
]

df["global_commodity_return_lag1"] = (
    df["Close"]
    .pct_change()
    .shift(1)
)

df = df.drop(columns="Close")

df.to_csv(
    "data/raw/global/global_commodity_index.csv",
    index=False
)

print("Saved data/raw/global/global_commodity_index.csv")