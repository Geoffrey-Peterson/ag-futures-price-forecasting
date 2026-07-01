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
# Global Manufacturing PMI
# OECD Composite Manufacturing PMI
# ======================================================

SERIES = "OECDPMIMANMEI"

print("Downloading Global Manufacturing PMI...")

series = fred.get_series(SERIES)

df = (
    series.rename("Close")
    .to_frame()
    .reset_index()
)

df.columns = [
    "Date",
    "Close"
]

df["global_pmi_return_lag1"] = (
    df["Close"]
    .pct_change()
    .shift(1)
)

df = df.drop(columns=["Close"])

output = "data/raw/global/global_pmi.csv"

df.to_csv(
    output,
    index=False
)

print(df.head())

print(f"\nSaved {output}")