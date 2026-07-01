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
# OECD Total Industrial Production
# ======================================================

SERIES = "OECDPRINTO01GYSAM"

print("Downloading OECD Total Industrial Production...")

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

df["oecd_ip_return_lag1"] = (
    df["Close"]
    .pct_change()
    .shift(1)
)

df = df.drop(columns=["Close"])

output = "data/raw/global/oecd_ip.csv"

df.to_csv(
    output,
    index=False
)

print(df.head())

print(f"\nSaved {output}")