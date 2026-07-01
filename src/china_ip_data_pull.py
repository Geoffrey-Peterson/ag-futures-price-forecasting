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
# China Industrial Production (OECD via FRED)
# ======================================================

SERIES = "CHNPRINTO01IXPYM"

print("Downloading China Industrial Production...")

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

df["china_ip_return_lag1"] = (
    df["Close"]
    .pct_change()
    .shift(1)
)

df = df.drop(columns=["Close"])

output = "data/raw/global/china_ip.csv"

df.to_csv(
    output,
    index=False
)

print(df.head())

print(f"\nSaved {output}")